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

# (num_tokens, dims): every model's dims at a few token counts; fewer and
# smaller for a vocab-wide LM head.
CASES = [
    (t, dims)
    for dims in op.MODEL_DIMS.values()
    for t in ((256, 2) if dims["O"] > 4096 else (4096, 129, 2))
]


class TestFp32ToBf16Split(OpContract, unittest.TestCase):
    OP = staticmethod(op.fp32_to_bf16_split)
    NATIVE = staticmethod(op.native_fp32_to_bf16_split)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        num_features = dims["O"]
        # A gradient of fp32 logits, magnitudes spread over 2^-40 .. 2^-10.
        scale_TO = torch.exp2(
            torch.empty(num_tokens, num_features, device="cuda").uniform_(-40, -10)
        )
        x_TO = torch.randn(num_tokens, num_features, device="cuda") * scale_TO
        # HiMidLoLinear stacks along the smaller of tokens and out_features.
        dim = 0 if num_features > num_tokens else 1
        self._layout = (num_tokens, dims["P"], dim)
        return [x_TO, dims["P"], dim], [None]  # backward only: no gradient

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

    def torchtitan_reference(self):
        from torchtitan.models.common.linear.hi_mid_lo_linear import (
            _split_into_bf16_pieces,
        )

        return inspect.unwrap(_split_into_bf16_pieces)


if __name__ == "__main__":
    unittest.main()
