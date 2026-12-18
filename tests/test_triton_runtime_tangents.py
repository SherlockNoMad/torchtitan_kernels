# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``TritonOp``'s ``tangents``: outputs that take no gradient."""

import unittest

import torch
from torchtitan_kernels.kernels.triton.runtime import TritonOp

# The tangents each backward call received, in call order.
_SEEN: list[int] = []


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    # 2 x, and a per-column count of positive entries (no gradient in math).
    (x,) = primals
    return [2 * x, (x > 0).sum(dim=0).to(x.dtype)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    (x,) = primals
    return [torch.empty_like(x), x.new_empty(x.shape[1:])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    _SEEN.append(len(tangents))
    return [2 * tangents[0]]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


def _op(name: str, tangents: tuple[int, ...] | None) -> TritonOp:
    return TritonOp(
        name,
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=2,
        grads=(0,),
        tangents=tangents,
    )


# The count takes no gradient; by default, every output does.
_TWICE_AND_COUNT = _op("test_twice_and_count", (0,))
_TWICE_AND_COUNT_EVERY = _op("test_twice_and_count_every", None)


def _count_sum_forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    # A count (no gradient) first, then x + 2 y.
    x, y = primals
    return [(x > 0).sum(dim=0).to(x.dtype), x + 2 * y]


def _count_sum_forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    x, _ = primals
    return [x.new_empty(x.shape[1:]), torch.empty_like(x)]


def _count_sum_backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [2 * tangents[0]]


def _count_sum_backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[1])]


# Only output 1 takes a gradient, so the backward's tangent 0 is output 1's:
# x's gradient is that tangent itself, y's comes from the backward op.
_COUNT_AND_SUM = TritonOp(
    "test_count_and_sum",
    forward=_count_sum_forward,
    forward_fake=_count_sum_forward_fake,
    backward=_count_sum_backward,
    backward_fake=_count_sum_backward_fake,
    num_outputs=2,
    grads=(("tangent", 0), 0),
    tangents=(1,),
)


class TestTritonOpTangents(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(0)
        x, tangent = torch.randn(2, 16, 8, device="cuda")
        return x.requires_grad_(True), tangent

    def test_output_without_gradient(self):
        # The count doesn't require grad (as native's wouldn't), and the
        # backward gets only the doubled output's tangent.
        x, tangent = self._inputs()
        twice, count = _TWICE_AND_COUNT(x)
        self.assertTrue(twice.requires_grad)
        self.assertFalse(count.requires_grad)
        _SEEN.clear()
        (grad_x,) = torch.autograd.grad(twice, x, tangent)
        self.assertEqual(_SEEN, [1])
        self.assertTrue(torch.equal(grad_x, 2 * tangent))
        # Compiled (the custom ops traced): the same.
        compiled = torch.compile(
            lambda x: _TWICE_AND_COUNT(x), backend="aot_eager", fullgraph=True
        )
        twice, count = compiled(x)
        self.assertFalse(count.requires_grad)
        (grad_x,) = torch.autograd.grad(twice, x, tangent)
        self.assertTrue(torch.equal(grad_x, 2 * tangent))

    def test_with_a_tangent_passed_on(self):
        # tangents=(1,) with ("tangent", 0): index 0 is the first listed
        # output's tangent, eager and compiled.
        torch.manual_seed(0)
        x, y, tangent = torch.randn(3, 16, 8, device="cuda")
        x.requires_grad_(True)
        y.requires_grad_(True)
        count, out = _COUNT_AND_SUM(x, y)
        self.assertFalse(count.requires_grad)
        grad_x, grad_y = torch.autograd.grad(out, (x, y), tangent)
        self.assertEqual(grad_x.data_ptr(), tangent.data_ptr())
        self.assertTrue(torch.equal(grad_y, 2 * tangent))
        compiled = torch.compile(
            lambda x, y: _COUNT_AND_SUM(x, y)[1], backend="aot_eager", fullgraph=True
        )
        grads = torch.autograd.grad(compiled(x, y), (x, y), tangent)
        self.assertTrue(torch.equal(grads[0], tangent))
        self.assertTrue(torch.equal(grads[1], 2 * tangent))

    def test_tangents_validated(self):
        for tangents in ((2,), (-1,), (0, 0)):
            with self.assertRaisesRegex(ValueError, "distinct output indices"):
                _op(f"test_bad_tangents_{len(tangents)}_{tangents[0]}", tangents)

    def test_every_output_by_default(self):
        x, tangent = self._inputs()
        twice, count = _TWICE_AND_COUNT_EVERY(x)
        self.assertTrue(twice.requires_grad)
        self.assertTrue(count.requires_grad)
        _SEEN.clear()
        (grad_x,) = torch.autograd.grad(twice, x, tangent)
        self.assertEqual(_SEEN, [2])
        self.assertTrue(torch.equal(grad_x, 2 * tangent))


if __name__ == "__main__":
    unittest.main()
