# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.moe_unpermute_and_unpad``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import OpContract, forward_backward
from torchtitan_kernels.interfaces import moe_unpermute_and_unpad as op

KERNEL = "torchtitan_kernels.interfaces.moe_unpermute_and_unpad.moe_unpermute_and_unpad"

# (rows R, dims, counts): every layout at a few row counts, with random
# segment sizes or with half the experts empty; then moe_permute_and_pad's
# docstring example, no EP, and a small D.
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
        return torch.tensor([2, 1, 1, 1])
    g = torch.Generator().manual_seed(seed)
    probs = torch.rand(ep, e, generator=g)
    if kind == "empty":
        probs[:, ::2] = 0
    segment = torch.multinomial(
        probs.flatten(), num_rows, replacement=True, generator=g
    )
    return torch.bincount(segment, minlength=ep * e)


def _permuted_indices(counts, ep_size, pad_multiple, num_rows):
    """moe_permute_and_pad's int32 indices for these counts, by loops."""
    counts = counts.tolist()
    e = len(counts) // ep_size
    starts = [sum(counts[:i]) for i in range(len(counts))]
    perm = [-1] * _round_up(num_rows + e * pad_multiple, pad_multiple)
    offset = 0
    for j in range(e):
        group_start = offset
        for r in range(ep_size):
            c, s = counts[r * e + j], starts[r * e + j]
            perm[offset : offset + c] = range(s, s + c)
            offset += c
        offset = group_start + _round_up(
            max(offset - group_start, pad_multiple), pad_multiple
        )
    return torch.tensor(perm, dtype=torch.int32, device="cuda")


def _padded_row_of_output(perm_P):
    """The padded row of each output row."""
    real = (perm_P >= 0).nonzero().squeeze(1)
    out = torch.empty_like(real)
    out[perm_P[real].long()] = real
    return out


class TestMoeUnpermuteAndUnpad(OpContract, unittest.TestCase):
    OP = staticmethod(op.moe_unpermute_and_unpad)
    NATIVE = staticmethod(op.native_moe_unpermute_and_unpad)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)

    def model_case(self, model, dims, num_tokens):
        return (num_tokens * dims["K"], dims, "random")

    def scalars(self, case):
        num_rows, dims, _ = case
        return {"input_shape": torch.Size((num_rows, dims["D"]))}

    def make_inputs(self, case, seed=0):
        num_rows, dims, kind = case
        torch.manual_seed(seed)
        counts_E = _counts(num_rows, dims, kind, seed)
        perm_P = _permuted_indices(counts_E, dims["EP"], dims["pad"], num_rows)
        # Padding rows hold expert outputs too (the grouped GEMM of zero
        # rows); the op drops them.
        y_PD = torch.randn(perm_P.shape[0], dims["D"], device="cuda")
        y_PD = y_PD.to(torch.bfloat16).requires_grad_()
        grad_RD = torch.randn(num_rows, dims["D"], device="cuda", dtype=torch.bfloat16)
        grad_RD[::7, ::3] = -0.0
        return [y_PD, perm_P], [grad_RD]

    def _split(self, case, k):
        """The first k rows as a batch of their own: primals, tangents and
        scalars, each padded row at its place in the k-row layout."""
        num_rows, dims, kind = case
        (y_PD, perm_P), (grad_RD,) = self.make_inputs(case)
        counts_E = _counts(num_rows, dims, kind, 0)
        ends = counts_E.cumsum(0)
        alone_counts_E = (ends.clamp(max=k) - (ends - counts_E)).clamp(min=0)
        alone_perm_P = _permuted_indices(alone_counts_E, dims["EP"], dims["pad"], k)
        alone_y_PD = y_PD.detach().new_zeros(alone_perm_P.shape[0], dims["D"])
        alone_y_PD[_padded_row_of_output(alone_perm_P)] = y_PD.detach()[
            _padded_row_of_output(perm_P)[:k]
        ]
        primals = [alone_y_PD.requires_grad_(), alone_perm_P]
        scalars = {"input_shape": torch.Size((k, dims["D"]))}
        return primals, [grad_RD[:k].clone()], scalars

    def _token_results(self, perm_P, results):
        # The output and each output row's gradient row.
        out_RD, grad_y_PD = results
        return [out_RD, grad_y_PD[_padded_row_of_output(perm_P)]]

    def test_batch_invariant(self):
        # The contract's test, with each split's own input_shape and layout.
        for backend in self._backends("is_batch_invariant"):
            for case in self.CASES:
                primals, tangents = self.make_inputs(case)
                batch = self._token_results(
                    primals[1],
                    forward_backward(
                        self._op,
                        primals,
                        tangents,
                        backend=backend,
                        **self.scalars(case),
                    ),
                )
                for k in self.batch_splits(primals):
                    with self.subTest(backend=backend, case=case, split=k):
                        alone_primals, alone_tangents, kw = self._split(case, k)
                        alone = forward_backward(
                            self._op,
                            alone_primals,
                            alone_tangents,
                            backend=backend,
                            **kw,
                        )
                        self.assert_bitwise(
                            self._token_results(alone_primals[1], alone),
                            [r[:k] for r in batch],
                        )

    def batch_splits(self, primals):
        num_rows = int((primals[1] >= 0).sum())
        return sorted(
            {k for k in (2, num_rows // 3, num_rows - 1) if 2 <= k < num_rows}
        )

    def unsupported_inputs(self, backend):
        (y_PD, perm_P), _ = self.make_inputs(self.CASES[0])
        return [
            [y_PD.double(), perm_P],
            [y_PD.t().contiguous().t(), perm_P],
            [y_PD, perm_P.long()],
        ]

    def torchtitan_reference(self):
        from torchtitan.models.common.moe import token_dispatcher

        if not hasattr(token_dispatcher, "_unpermute_and_unpad"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(token_dispatcher._unpermute_and_unpad)

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _unpermute_and_unpad runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        try:
            from torchtitan.models.common.moe.token_dispatcher import (
                _unpermute_and_unpad,
            )
        except ImportError:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels

        case = self.CASES[0]
        primals, tangents = self.make_inputs(case)
        kw = self.scalars(case)
        triton = op._triton_moe_unpermute_and_unpad
        with mock.patch.object(
            op, "_triton_moe_unpermute_and_unpad", wraps=triton
        ) as spy:
            with override_kernels({"moe_unpermute_and_unpad": KERNEL}):
                got = forward_backward(_unpermute_and_unpad, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                inspect.unwrap(_unpermute_and_unpad), primals, tangents, **kw
            ),
        )

    def test_layout(self):
        # out[perm[p]] = y[p]; the gradient gathers, zero on padding rows.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                out_RD, grad_y_PD = forward_backward(
                    op.native_moe_unpermute_and_unpad,
                    primals,
                    tangents,
                    **self.scalars(case),
                )
                y_PD, perm_P = primals[0].detach(), primals[1]
                rows = _padded_row_of_output(perm_P)
                self.assert_bitwise([out_RD], [y_PD[rows]])
                grad_RD = tangents[0]
                want_PD = torch.cat([grad_RD, grad_RD.new_zeros(1, grad_RD.shape[1])])
                self.assert_bitwise([grad_y_PD], [want_PD[perm_P.long()]])

    def test_triton_strided_grad(self):
        # The output gradient in other layouts, bitwise with native: a
        # column-major copy, every other column of a wider buffer and
        # stride-0 expands. The gradient's gather read columns at stride 1
        # whatever the layout, so these were silently wrong before.
        for case in self.CASES[:3] + self.CASES[-3:]:
            primals, (grad_RD,) = self.make_inputs(case)
            num_rows, dim = grad_RD.shape
            wide = torch.full((num_rows, 2 * dim), float("nan"), device="cuda")
            wide = wide.to(grad_RD.dtype)
            wide[:, ::2] = grad_RD
            for name, grad in [
                ("column-major", grad_RD.t().contiguous().t()),
                ("inner stride 2", wide[:, ::2]),
                ("expand columns", grad_RD[:, :1].expand(num_rows, dim)),
                ("expand all", grad_RD[:1, :1].expand(num_rows, dim)),
            ]:
                with self.subTest(case=case, layout=name):
                    kw = self.scalars(case)
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, [grad], backend="triton", **kw
                        ),
                        forward_backward(
                            op.native_moe_unpermute_and_unpad, primals, [grad], **kw
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
