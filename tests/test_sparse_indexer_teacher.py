# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_teacher``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import sparse_indexer_teacher as op
from torchtitan_kernels.kernels.inductor_triton.sparse_indexer_teacher import REGION

# Each flavor's softmax_scale: the main attention's, 1 / sqrt(query-key head
# dim) (DeepSeek-V4's 512-wide heads; Kimi's 128 + 64 MLA query-key dims).
SOFTMAX_SCALES = {
    "DeepSeek-V4 deepseek_v4_flash": 512**-0.5,
    "DeepSeek-V4 deepseek_v4_pro": 512**-0.5,
    "Kimi K3.1 Kimi-K3.1-Pro": 192**-0.5,
}

# (num_tokens, model): every model at the default chunk_size (128 queries) and
# at shorter last chunks.
CASES = [(t, model) for model in op.MODEL_DIMS for t in (128, 37, 2)]


def make_valid(num_tokens, num_slots):
    """Usable slots first: early tokens of a document have fewer candidates."""
    num_valid_T = torch.randint(num_slots + 1, (num_tokens,), device="cuda")
    num_valid_T[0] = num_slots
    return torch.arange(num_slots, device="cuda") < num_valid_T.unsqueeze(-1)


class TestSparseIndexerTeacher(OpContract, unittest.TestCase):
    OP = staticmethod(op.sparse_indexer_teacher)
    NATIVE = staticmethod(op.native_sparse_indexer_teacher)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # One query chunk.
        return (min(num_tokens, 128), model)

    def make_inputs(self, case, seed=0):
        num_tokens, model = case
        num_heads, num_slots = op.MODEL_DIMS[model]["H"], op.MODEL_DIMS[model]["K"]
        softmax_scale = SOFTMAX_SCALES[model]
        torch.manual_seed(seed)
        # Raw q . k: about unit variance once scaled.
        logits_THK = torch.randn(num_tokens, num_heads, num_slots, device="cuda").div_(
            softmax_scale
        )
        # The kernel's LSE covers the selected slots plus the window and the
        # sink, so every probability is below 1. It comes as a [H, T] tensor,
        # transposed, and sliced to the chunk.
        lse_TH = torch.logsumexp(logits_THK * softmax_scale, dim=-1)
        lse_TH += torch.nn.functional.softplus(torch.randn_like(lse_TH))
        lse_HN = torch.cat((lse_TH.t(), torch.randn(num_heads, 3, device="cuda")), 1)
        attn_lse_TH = lse_HN.t()[:num_tokens]
        valid_TK = make_valid(num_tokens, num_slots)
        # The teacher runs without gradient.
        return [logits_THK, attn_lse_TH, valid_TK], [None]

    def scalars(self, case):
        _, model = case
        return dict(
            softmax_scale=SOFTMAX_SCALES[model], num_heads=op.MODEL_DIMS[model]["H"]
        )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: the sum over heads adds in Inductor's order. Every term
        # is positive, so each order is within H * 2^-24 (H <= 128) of the
        # exact sum, relative.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, _ = self.make_inputs(case)
                kw = self.scalars(case)
                got = op.sparse_indexer_teacher(
                    *primals, backend="inductor_triton", **kw
                )
                want = op.native_sparse_indexer_teacher(*primals, **kw)
                torch.testing.assert_close(got, want, rtol=2**-16, atol=0)

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4.compressor import (
            _sparse_indexer_teacher_chunk,
        )

        teacher = inspect.unwrap(_sparse_indexer_teacher_chunk)

        # torchtitan takes every argument by keyword.
        def reference(logits_THK, attn_lse_TH, valid_TK, **scalars):
            return teacher(
                logits_THK=logits_THK,
                attn_lse_TH=attn_lse_TH,
                valid_TK=valid_TK,
                **scalars,
            )

        return reference


if __name__ == "__main__":
    unittest.main()
