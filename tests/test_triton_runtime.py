# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.kernels.triton.runtime``."""

import unittest

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    x, y = primals
    return [x + 2 * y]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [2 * tangents[0]]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[1])]


# x + 2 * y: x's gradient is the tangent itself, which the backward custom op
# can't return.
_ADD_TWICE = TritonOp(
    "test_add_twice",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(("tangent", 0), 0),
)


# The backward's last call: v's tangent and x's gradient.
_HALVES_SEEN: list[torch.Tensor] = []


def _halves_forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    (x,) = primals
    return [2 * x[:, :8]]


def _halves_forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    (x,) = primals
    return [x.new_empty(x.shape[0], 8)]


def _halves_backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    grad_x = torch.cat([2 * tangents[0], tangents[1]], dim=1)
    _HALVES_SEEN[:] = [tangents[1], grad_x]
    return [grad_x]


def _halves_backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [tangents[0].new_empty(tangents[0].shape[0], 16)]


def _second_half(primals: list[torch.Tensor]) -> torch.Tensor:
    return primals[0][:, 8:]


# x [N, 16] -> (2 * x[:, :8], x[:, 8:]): the second output is a view of x, and
# the backward writes its tangent into x's gradient. It saves nothing, so an
# unused view's zero tangent comes from the view's recorded shape.
_DOUBLE_FIRST_HALF = TritonOp(
    "test_double_first_half",
    forward=_halves_forward,
    forward_fake=_halves_forward_fake,
    backward=_halves_backward,
    backward_fake=_halves_backward_fake,
    num_outputs=1,
    grads=(0,),
    saved_primals=(),
    saved_results=(),
    view_outputs=(_second_half,),
)


class TestTritonOp(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(0)
        x, y, tangent = torch.randn(3, 16, 8, device="cuda")
        return x.requires_grad_(True), y.requires_grad_(True), tangent

    def test_tangent_gradient_passed_on(self):
        # Eager: x's gradient is the tangent, not a copy; y's comes from the
        # backward op. Compiled (the custom ops traced): the same values.
        x, y, tangent = self._inputs()
        (out,) = _ADD_TWICE(x, y)
        grad_x, grad_y = torch.autograd.grad(out, (x, y), tangent)
        self.assertEqual(grad_x.data_ptr(), tangent.data_ptr())
        self.assertTrue(torch.equal(grad_y, 2 * tangent))
        for backend in ("aot_eager", "inductor"):
            with self.subTest(backend=backend):
                torch._dynamo.reset()
                compiled = torch.compile(
                    lambda x, y: _ADD_TWICE(x, y)[0], backend=backend, fullgraph=True
                )
                grads = torch.autograd.grad(compiled(x, y), (x, y), tangent)
                self.assertTrue(torch.equal(grads[0], tangent))
                self.assertTrue(torch.equal(grads[1], 2 * tangent))

    def test_view_output(self):
        # The view aliases x as x[:, 8:] does, eager, compiled and captured in
        # a CUDA graph; its tangent reaches the backward, whose gradient is x's
        # (autograd adds none of its own).
        torch.manual_seed(0)
        x = torch.randn(5, 24, device="cuda")[:, 4:20].requires_grad_(True)
        tangents = torch.randn(2, 5, 8, device="cuda").unbind()
        want_grad = torch.cat([2 * tangents[0], tangents[1]], dim=1)

        def check(fn):
            out, view = fn(x)
            self.assertEqual(
                (view.untyped_storage().data_ptr(), view.storage_offset()),
                (x.untyped_storage().data_ptr(), x[:, 8:].storage_offset()),
            )
            self.assertEqual(view.stride(), x[:, 8:].stride())
            self.assertTrue(torch.equal(out, 2 * x[:, :8]))
            (grad_x,) = torch.autograd.grad((out, view), x, tangents)
            self.assertTrue(torch.equal(_HALVES_SEEN[0], tangents[1]))
            self.assertTrue(torch.equal(grad_x, want_grad))
            return grad_x

        grad_x = check(_DOUBLE_FIRST_HALF)
        self.assertEqual(grad_x.data_ptr(), _HALVES_SEEN[1].data_ptr())
        for backend in ("aot_eager", "inductor"):
            with self.subTest(backend=backend):
                torch._dynamo.reset()
                check(
                    torch.compile(_DOUBLE_FIRST_HALF, backend=backend, fullgraph=True)
                )
        # Unused, the view's tangent reads as zeros.
        (out, _) = _DOUBLE_FIRST_HALF(x)
        torch.autograd.grad(out, x, tangents[0])
        self.assertTrue(torch.equal(_HALVES_SEEN[0], torch.zeros_like(tangents[1])))
        # Warm up on a side stream, then capture (a new leaf: x's gradient
        # node holds the default stream).
        x = x.detach().requires_grad_(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            check(_DOUBLE_FIRST_HALF)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, view = _DOUBLE_FIRST_HALF(x)
            (grad_x,) = torch.autograd.grad((out, view), x, tangents)
        graph.replay()
        self.assertEqual(view.data_ptr(), x[:, 8:].data_ptr())
        self.assertTrue(torch.equal(grad_x, want_grad))

    def test_bad_tangent_gradient_raises(self):
        for bad in [("tangnet", 0), ("tangent", 1), ("tangent", -1), ("tangent",)]:
            with self.subTest(grads=bad), self.assertRaises(ValueError):
                TritonOp(
                    "test_bad_tangent_gradient",
                    forward=_forward,
                    forward_fake=_forward_fake,
                    backward=_backward,
                    backward_fake=_backward_fake,
                    num_outputs=1,
                    grads=(bad, 0),
                )


if __name__ == "__main__":
    unittest.main()
