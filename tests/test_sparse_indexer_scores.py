# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_scores``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import sparse_indexer_scores as op
from torchtitan_kernels.kernels.inductor_triton.sparse_indexer_scores import REGION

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
    REGION = REGION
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

    def unsupported_inputs(self, backend):
        logits_THK, idx_w_TH, valid_TK = self.make_inputs(CASES[0])[0]
        return [
            [logits_THK.float(), idx_w_TH.float(), valid_TK],
            [logits_THK, idx_w_TH, valid_TK.int()],
            [
                logits_THK.transpose(1, 2).contiguous().transpose(1, 2),
                idx_w_TH,
                valid_TK,
            ],
            # 16 heads: no model's, so no specialization's.
            [logits_THK[:, :16].contiguous(), idx_w_TH[:, :16].contiguous(), valid_TK],
            # Inductor compiles each symbolic size as >= 2.
            [logits_THK[:1], idx_w_TH[:1], valid_TK[:1]],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. From 32k tokens (64 heads x 1024 slots)
        # the logits span 2^31 elements, past the int32 guards.
        for dims in op.MODEL_DIMS.values():
            num_tokens = 2**31 // (dims["H"] * dims["K"])
            kw = dict(device="meta", dtype=torch.bfloat16)
            primals = [
                torch.empty(num_tokens, dims["H"], dims["K"], **kw),
                torch.empty(num_tokens, dims["H"], **kw),
                torch.empty(num_tokens, dims["K"], device="meta", dtype=torch.bool),
            ]
            with self.subTest(dims=dims):
                self.assertEqual(
                    REGION.specialization(primals),
                    f"bf16_{dims['H']}_heads_int64_indexing",
                )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's sums over heads (forward) and slots (the
        # weights' gradient) add in their own order. Up to 15 in a million
        # results differ by a bf16 ulp, or, where the sum cancels, by fp32
        # rounding relative to the largest result.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    self._op, primals, tangents, backend="inductor_triton"
                )
                want = forward_backward(self.NATIVE, primals, tangents)
                for g, w in zip(got, want, strict=True):
                    atol = 1e-5 * w[w.isfinite()].abs().max().item()
                    torch.testing.assert_close(g, w, rtol=2**-7, atol=atol)

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4.compressor import _weighted_relu_scores

        return inspect.unwrap(_weighted_relu_scores)


if __name__ == "__main__":
    unittest.main()
