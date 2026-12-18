# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.fp32_to_bf16_split``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import fp32_to_bf16_split as op
from torchtitan_kernels.kernels.inductor_triton.fp32_to_bf16_split import recipe, REGION

# (num_tokens, dims): every model's dims at a few token counts; fewer and
# smaller for a vocab-wide LM head. Then the smallest LM head at as many
# tokens as its out_features, the fewest at which HiMidLoLinear stacks an LM
# head's pieces as columns (hi_mid_columns and its int64-indexed copy).
_TP8_LM_HEAD = op.MODEL_DIMS["Muse Spark 816B-A42B (TP8) LM head"]
CASES = [
    (t, dims)
    for dims in op.MODEL_DIMS.values()
    for t in ((256, 2) if dims["O"] > 4096 else (4096, 129, 2))
] + [(_TP8_LM_HEAD["O"], _TP8_LM_HEAD)]


class TestFp32ToBf16Split(OpContract, unittest.TestCase):
    OP = staticmethod(op.fp32_to_bf16_split)
    NATIVE = staticmethod(op.native_fp32_to_bf16_split)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        # HiMidLoLinear stacks along the smaller of tokens and out_features.
        dim = recipe.stack_dim(num_tokens, dims["O"])
        self._layout = (num_tokens, dims["P"], dim)
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            num_features=dims["O"],
            num_pieces=dims["P"],
            dim=dim,
        )
        return primals, [None]  # backward only: no gradient

    def slice_tokens(self, tensors, k):
        # With dim 0 the output is [P * T, O], tokens within each piece: take the
        # first k rows of each piece. Everything else is token-major.
        num_tokens, num_pieces, dim = self._layout
        sliced = []
        for t in tensors:
            if (
                dim == 0
                and isinstance(t, torch.Tensor)
                and len(t) == num_pieces * num_tokens
            ):
                pieces_PTO = t.unflatten(0, (num_pieces, num_tokens))
                sliced.append(pieces_PTO[:, :k].flatten(0, 1))
            else:
                sliced += super().slice_tokens([t], k)
        return sliced

    def unsupported_inputs(self, backend):
        x_TO = torch.randn(64, 256, device="cuda")
        return [
            [x_TO.bfloat16(), 3, 1],
            [x_TO.t().contiguous().t(), 3, 1],
            [x_TO, 4, 1],
            [x_TO, 3, -1],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. 2^31 elements or more overflow the int32
        # specializations' indexing, a guard they check, so the int64 ones run.
        for (num_tokens, num_features, num_pieces), name in [
            ((2**14, 202048, 2), "hi_mid_rows_int64_indexing"),
            ((2**20, 202048, 2), "hi_mid_columns_int64_indexing"),
            ((2**20, 25256, 2), "hi_mid_columns_int64_indexing"),
            ((2**20, 896, 3), "hi_mid_lo_columns_int64_indexing"),
            ((2**20, 512, 3), "hi_mid_lo_columns"),
        ]:
            x_TO = torch.empty(num_tokens, num_features, device="meta")
            dim = recipe.stack_dim(num_tokens, num_features)
            with self.subTest(name=name, num_features=num_features):
                self.assertEqual(REGION.specialization([x_TO, num_pieces, dim]), name)

    def torchtitan_reference(self):
        from torchtitan.models.common.linear.hi_mid_lo_linear import (
            _split_into_bf16_pieces,
        )

        return inspect.unwrap(_split_into_bf16_pieces)


if __name__ == "__main__":
    unittest.main()
