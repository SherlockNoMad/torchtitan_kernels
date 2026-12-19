# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.moe_permute_and_pad``."""

import importlib.util
import inspect
import unittest
from unittest import mock

import torch

from contract import OpContract, forward_backward
from torchtitan_kernels.interfaces import moe_permute_and_pad as op

KERNEL = "torchtitan_kernels.interfaces.moe_permute_and_pad.moe_permute_and_pad"

# (received rows R, dims, counts): every layout at a few row counts, with
# random segment sizes or with half the experts empty; then the docstring's
# example, no EP, and D <= 32 (ATen's small-stride index_put).
CASES = (
    [(r, dims, "random") for dims in op.MODEL_DIMS.values() for r in (2048, 1031, 16)]
    + [(2048, dims, "empty") for dims in op.MODEL_DIMS.values()]
    + [
        (5, {"D": 64, "K": 1, "EP": 2, "e": 2, "pad": 4}, "example"),
        (300, {"D": 33, "K": 1, "EP": 1, "e": 8, "pad": 16}, "random"),
        (100, {"D": 16, "K": 1, "EP": 3, "e": 5, "pad": 8}, "empty"),
    ]
)


def _round_up(x, y):
    return (x + y - 1) // y * y


def _counts(num_rows, dims, kind, seed):
    """Rows per (rank, local expert) segment, rank-major, summing to R."""
    ep, e = dims["EP"], dims["e"]
    if kind == "example":
        return torch.tensor([2, 1, 1, 1], device="cuda")
    g = torch.Generator().manual_seed(seed)
    probs = torch.rand(ep, e, generator=g)
    if kind == "empty":
        probs[:, ::2] = 0
    segment = torch.multinomial(
        probs.flatten(), num_rows, replacement=True, generator=g
    )
    return torch.bincount(segment, minlength=ep * e).cuda()


def _expected_layout(counts, ep_size, pad_multiple, num_rows):
    """The documented permuted indices and group sizes, by loops."""
    counts = counts.tolist()
    e = len(counts) // ep_size
    starts = [sum(counts[:i]) for i in range(len(counts))]
    perm = [-1] * _round_up(num_rows + e * pad_multiple, pad_multiple)
    sizes, offset = [], 0
    for j in range(e):
        group_start = offset
        for r in range(ep_size):
            c, s = counts[r * e + j], starts[r * e + j]
            perm[offset : offset + c] = range(s, s + c)
            offset += c
        sizes.append(_round_up(max(offset - group_start, pad_multiple), pad_multiple))
        offset = group_start + sizes[-1]
    return (
        torch.tensor(perm, dtype=torch.int32, device="cuda"),
        torch.tensor(sizes, dtype=torch.int32, device="cuda"),
    )


def _output_row_of_input(perm_P):
    """The output row of each input row."""
    real = (perm_P >= 0).nonzero().squeeze(1)
    out = torch.empty_like(real)
    out[perm_P[real].long()] = real
    return out


@unittest.skipIf(importlib.util.find_spec("torchao") is None, "torchao not installed")
class TestMoePermuteAndPad(OpContract, unittest.TestCase):
    OP = staticmethod(op.moe_permute_and_pad)
    NATIVE = staticmethod(op.native_moe_permute_and_pad)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)

    def model_case(self, model, dims, num_tokens):
        return (num_tokens * dims["K"], dims, "random")

    def scalars(self, case):
        return {"ep_size": case[1]["EP"], "pad_multiple": case[1]["pad"]}

    def make_inputs(self, case, seed=0):
        num_rows, dims, kind = case
        torch.manual_seed(seed)
        x_RD = torch.randn(num_rows, dims["D"], device="cuda", dtype=torch.bfloat16)
        counts_E = _counts(num_rows, dims, kind, seed)
        p = _round_up(num_rows + dims["e"] * dims["pad"], dims["pad"])
        grad_PD = torch.randn(p, dims["D"], device="cuda", dtype=torch.bfloat16)
        # Some -0.0 gradients: the reference's backward makes them +0.0.
        grad_PD[::7, ::3] = -0.0
        # The layout's scalars, for _first_tokens: the batch-invariance test
        # splits the inputs it made last.
        self._layout = (dims["EP"], dims["pad"])
        return [x_RD.requires_grad_(), counts_E], [grad_PD, None, None]

    def _first_tokens(self, primals, tangents, k):
        # The first k rows, with the counts cut to them; the output gradient's
        # rows follow each batch's padded layout, so give the first k rows the
        # same gradients at their rows of the k-row layout.
        x_RD, counts_E = primals
        ends = counts_E.cumsum(0)
        alone_counts_E = (ends.clamp(max=k) - (ends - counts_E)).clamp(min=0)
        perm_P, _ = _expected_layout(counts_E, *self._layout, x_RD.shape[0])
        alone_perm_P, _ = _expected_layout(alone_counts_E, *self._layout, k)
        grad_PD = tangents[0]
        alone_grad_PD = grad_PD.new_zeros(alone_perm_P.shape[0], grad_PD.shape[1])
        alone_grad_PD[_output_row_of_input(alone_perm_P)] = grad_PD[
            _output_row_of_input(perm_P)[:k]
        ]
        alone_x_RD = self.slice_tokens([x_RD], k)[0]
        return [alone_x_RD, alone_counts_E], [alone_grad_PD, None, None]

    def _token_results(self, primals, results):
        # Each input row's output row, and the input's gradient.
        padded_PD, perm_P, _, grad_x_RD = results
        return [padded_PD[_output_row_of_input(perm_P)], grad_x_RD]

    def unsupported_inputs(self, backend):
        (x_RD, counts_E), _ = self.make_inputs(self.CASES[0])
        return [
            [x_RD.double(), counts_E],
            [x_RD.t().contiguous().t(), counts_E],
            [x_RD, counts_E.float()],
            [x_RD, counts_E.cpu()],
        ]

    def torchtitan_reference(self):
        from torchtitan.models.common.moe import token_dispatcher

        if not hasattr(token_dispatcher, "_permute_and_pad"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(token_dispatcher._permute_and_pad)

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _permute_and_pad runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        try:
            from torchtitan.models.common.moe.token_dispatcher import (
                _permute_and_pad,
            )
        except ImportError:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels

        case = self.CASES[0]
        primals, tangents = self.make_inputs(case)
        kw = self.scalars(case)
        triton = op._triton_moe_permute_and_pad
        with mock.patch.object(op, "_triton_moe_permute_and_pad", wraps=triton) as spy:
            with override_kernels({"moe_permute_and_pad": KERNEL}):
                got = forward_backward(_permute_and_pad, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(inspect.unwrap(_permute_and_pad), primals, tangents, **kw),
        )

    def test_layout(self):
        # The documented indices, group sizes, zero padding rows, and the
        # gradient 0 + grad_output[p] (+0.0 for -0.0).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                padded_PD, perm_P, sizes_e, grad_x_RD = forward_backward(
                    op.native_moe_permute_and_pad, primals, tangents, **kw
                )
                x_RD = primals[0].detach()
                want_perm_P, want_sizes_e = _expected_layout(
                    primals[1], kw["ep_size"], kw["pad_multiple"], x_RD.shape[0]
                )
                self.assertTrue(torch.equal(perm_P, want_perm_P))
                self.assertTrue(torch.equal(sizes_e, want_sizes_e))
                want_PD = torch.cat([x_RD, x_RD.new_zeros(1, x_RD.shape[1])])[
                    want_perm_P.long()
                ]
                self.assert_bitwise([padded_PD], [want_PD])
                rows = _output_row_of_input(want_perm_P)
                self.assert_bitwise([grad_x_RD], [tangents[0][rows] + 0.0])


if __name__ == "__main__":
    unittest.main()
