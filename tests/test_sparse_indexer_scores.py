# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_scores``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import sparse_indexer_scores as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


def make_valid(num_tokens, num_slots):
    """Usable slots first: early tokens of a document have fewer candidates."""
    num_valid_T = torch.randint(num_slots + 1, (num_tokens,), device="cuda")
    num_valid_T[0] = num_slots
    return torch.arange(num_slots, device="cuda") < num_valid_T.unsqueeze(-1)


class TestSparseIndexerScores(OpContract, unittest.TestCase):
    OP = staticmethod(op.sparse_indexer_scores)
    NATIVE = staticmethod(op.native_sparse_indexer_scores)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        num_heads, num_slots = dims["H"], dims["K"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # q . k over a 128-wide indexer head; the weights carry the softmax
        # scale and 1 / sqrt(H).
        logits_THK = (
            torch.randn(num_tokens, num_heads, num_slots, **kw)
            .mul_(8)
            .requires_grad_(True)
        )
        idx_w_TH = (
            torch.randn(num_tokens, num_heads, **kw)
            .mul_((128 * num_heads) ** -0.5)
            .requires_grad_(True)
        )
        valid_TK = make_valid(num_tokens, num_slots)
        return [logits_THK, idx_w_TH, valid_TK], [
            torch.randn(num_tokens, num_slots, **kw)
        ]

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4.compressor import _weighted_relu_scores

        return inspect.unwrap(_weighted_relu_scores)


if __name__ == "__main__":
    unittest.main()
