# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``TritonOp``'s ``saved_primals`` and ``saved_results``: only what the
backward reads stays alive for it."""

import unittest

import torch
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    # a = x * exp(s) and b = x + 1, the outputs; exp(s), for the backward.
    x, s = primals
    scale = s.exp()
    return [x * scale, x + 1, scale]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    x, s = primals
    return [torch.empty_like(x), torch.empty_like(x), torch.empty_like(s)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    # exp(s) is the last result whether every result is saved or only it.
    grad_a, grad_b = tangents
    return [grad_a * results[-1] + grad_b]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(tangents[0])]


def _op(name: str, **saved) -> TritonOp:
    return TritonOp(
        name,
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=2,
        grads=(0, None),
        **saved,
    )


# The backward reads exp(s) alone: neither primal nor either output is saved.
_SAVES_SCALE = _op("test_saves_scale", saved_primals=(), saved_results=(2,))
_SAVES_EVERY = _op("test_saves_every")


class TestTritonOpSaved(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(0)
        x, grad_a, grad_b = torch.randn(3, 16, 8, device="cuda")
        s = torch.randn(8, device="cuda")
        return x.requires_grad_(True), s, grad_a, grad_b

    def _forward_backward(self, fn, x, s, grad_a, grad_b):
        """The tensors autograd saves for the backward, the outputs, and x's
        gradient."""
        packed = []

        def pack(t: torch.Tensor) -> torch.Tensor:
            packed.append(t)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            a, b = fn(x, s)
        (grad_x,) = torch.autograd.grad((a, b), x, (grad_a, grad_b))
        return packed, (a, b), grad_x

    def test_saves_only_declared(self):
        # Eager and compiled (the custom ops traced; Inductor's partitioner
        # saves what the backward op reads): exp(s) alone is saved, not x, s
        # or the outputs, and the gradient is the one saving every result
        # gives.
        x, s, grad_a, grad_b = self._inputs()
        _, _, want = self._forward_backward(_SAVES_EVERY, x, s, grad_a, grad_b)
        compiled = {
            backend: torch.compile(
                lambda x, s: _SAVES_SCALE(x, s), backend=backend, fullgraph=True
            )
            for backend in ("aot_eager", "inductor")
        }
        for name, fn in [("eager", _SAVES_SCALE), *compiled.items()]:
            with self.subTest(fn=name):
                torch._dynamo.reset()
                packed, outputs, grad_x = self._forward_backward(
                    fn, x, s, grad_a, grad_b
                )
                self.assertEqual([t.shape for t in packed], [s.shape])
                unsaved = {t.data_ptr() for t in (x, s, *outputs)}
                self.assertFalse(unsaved & {t.data_ptr() for t in packed})
                self.assertTrue(torch.equal(grad_x, want))

    def test_unsaved_output_reads_zero_tangent(self):
        # Only a reaches the loss: b's tangent, None, reads as zeros of b's
        # shape though b isn't saved, eager and compiled.
        x, s, grad_a, _ = self._inputs()
        (want,) = torch.autograd.grad(_SAVES_EVERY(x, s)[0], x, grad_a)
        compiled = torch.compile(
            lambda x, s: _SAVES_SCALE(x, s), backend="aot_eager", fullgraph=True
        )
        for name, fn in [("eager", _SAVES_SCALE), ("aot_eager", compiled)]:
            with self.subTest(fn=name):
                a, _ = fn(x, s)
                (grad_x,) = torch.autograd.grad(a, x, grad_a)
                self.assertTrue(torch.equal(grad_x, want))

    def test_cuda_graph(self):
        # Forward and backward captured together, then replayed.
        x, s, grad_a, grad_b = self._inputs()
        _, _, want = self._forward_backward(_SAVES_EVERY, x, s, grad_a, grad_b)
        static_x = x.detach().requires_grad_(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._forward_backward(_SAVES_SCALE, static_x, s, grad_a, grad_b)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _, _, grad_x = self._forward_backward(
                _SAVES_SCALE, static_x, s, grad_a, grad_b
            )
        graph.replay()
        self.assertTrue(torch.equal(grad_x, want))

    def test_saved_validated(self):
        for i, (saved, message) in enumerate(
            [
                (dict(saved_primals=(2,)), "distinct primal indices below 2"),
                (dict(saved_primals=(-1,)), "distinct primal indices below 2"),
                (dict(saved_primals=(0, 0)), "distinct primal indices below 2"),
                (dict(saved_results=(-1,)), "distinct non-negative result"),
                (dict(saved_results=(1, 1)), "distinct non-negative result"),
            ]
        ):
            with self.subTest(saved=saved), self.assertRaisesRegex(ValueError, message):
                _op(f"test_bad_saved_{i}", **saved)


if __name__ == "__main__":
    unittest.main()
