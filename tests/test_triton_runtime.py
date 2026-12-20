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

    def test_bad_tangent_gradient_raises(self):
        for bad in [
            ("tangnet", 0),
            ("tangent", 1),
            ("tangent", -1),
            ("tangent",),
            ("tangent", 0, 1),
            ("tangent", 0, 1, 0.5),
        ]:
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
