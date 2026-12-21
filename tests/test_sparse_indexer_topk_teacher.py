# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_topk_teacher``."""

import inspect
import math
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import sparse_indexer_topk_teacher as op

# Each family's softmax_scale: the main attention's, 1 / sqrt(query-key head
# dim) (DeepSeek-V4's 512-wide heads; Kimi's 128 + 64 MLA query-key dims).
SOFTMAX_SCALES = {"DeepSeek-V4": 512**-0.5, "Kimi K3.1": 192**-0.5}

# Tokens per document in the model cases: DeepSeek-V4's context length (its
# flavors' maximum), also a usual Kimi K3.1 training length.
SEQ_LEN = 4096

# (num_tokens, model, num_docs, padded): every model in one document of a few
# hundred tokens (K = tokens // R, not a multiple of 4 for DeepSeek-V4) and
# of 129 tokens (a 1-token last chunk); packed documents and padding at the
# TP1 flavors.
CASES = [
    *[(520, model, 1, False) for model in op.MODEL_DIMS],
    *[(129, model, 1, False) for model in op.MODEL_DIMS],
    *[(1000, model, 3, True) for model in op.MODEL_DIMS if "(TP" not in model],
]


def _family(model):
    return "Kimi K3.1" if model.startswith("Kimi K3.1") else "DeepSeek-V4"


def doc_cuts(num_tokens, num_docs):
    """Document boundaries: ``num_docs`` documents of about equal length."""
    return torch.linspace(0, num_tokens, num_docs + 1).round().long().tolist()


def make_primals(num_tokens, dims, num_docs, padded, seed=0):
    """One microbatch of ``num_docs`` packed documents: queries, the key pool
    (T // R rows, each document's rows packed in order), the indexer's
    document-local selections (usable slots first, random rows among the
    ones a token may see), their pool rows, an LSE and a padding mask."""
    num_heads, head_dim, index_topk, ratio = (
        dims["H"],
        dims["D"],
        dims["K"],
        dims["R"],
    )
    torch.manual_seed(seed)
    cuts = doc_cuts(num_tokens, num_docs)
    lengths = torch.diff(torch.tensor(cuts))
    max_k = int(lengths.max())
    num_slots = min(index_topk, max_k // ratio)
    doc_T = torch.repeat_interleave(
        torch.arange(num_docs), lengths, output_size=num_tokens
    ).cuda()
    starts = torch.tensor(cuts[:-1]).cuda()
    pos_T = torch.arange(num_tokens, device="cuda") - starts[doc_T]
    cu_compressed = torch.nn.functional.pad((lengths // ratio).cumsum(0), (1, 0))
    visible_T = (pos_T + 1) // ratio
    rows_TK = (
        torch.rand(num_tokens, num_slots, device="cuda")
        * visible_T[:, None].clamp(min=1)
    ).long()
    valid_TK = torch.arange(num_slots, device="cuda") < visible_T[:, None]
    topk_indices_TK = torch.where(valid_TK, rows_TK, -1).int()
    gather_TK = torch.where(
        valid_TK, rows_TK + cu_compressed.cuda()[doc_T, None], 0
    ).int()
    q_THD = torch.randn(num_tokens, num_heads, head_dim, device="cuda").bfloat16()
    cmp_k_SD = torch.randn(num_tokens // ratio, head_dim, device="cuda").bfloat16()
    # The attention's LSE also covers the window and the sink, so every
    # probability is below 1. It comes as a [H, T] tensor, transposed.
    lse_HT = torch.randn(num_heads, num_tokens, device="cuda")
    lse_HT += math.log(num_slots + 1) + 2
    padding_mask_T = None
    if padded:
        padding_mask_T = torch.arange(num_tokens, device="cuda") >= num_tokens - 37
    return [q_THD, cmp_k_SD, topk_indices_TK, gather_TK, lse_HT.t(), padding_mask_T]


class TestSparseIndexerTopkTeacher(OpContract, unittest.TestCase):
    OP = staticmethod(op.sparse_indexer_topk_teacher)
    NATIVE = staticmethod(op.native_sparse_indexer_topk_teacher)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    # The key pool isn't indexed by token.
    NON_TOKEN_PRIMALS = (1,)

    def model_case(self, model, dims, num_tokens):
        # Documents of SEQ_LEN tokens, without padding.
        return (num_tokens, model, max(1, num_tokens // SEQ_LEN), False)

    def make_inputs(self, case, seed=0):
        num_tokens, model, num_docs, padded = case
        primals = make_primals(
            num_tokens, op.MODEL_DIMS[model], num_docs, padded, seed=seed
        )
        # The teacher runs without gradient.
        return primals, [None]

    def scalars(self, case):
        _, model, _, _ = case
        return dict(
            softmax_scale=SOFTMAX_SCALES[_family(model)],
            num_heads=op.MODEL_DIMS[model]["num_heads"],
            chunk_size=op.CHUNK_SIZE,
        )

    def torchtitan_reference(self):
        # The function is SherlockNoMad/torchtitan#17's; torchtitan before it
        # inlines the chunk loop in SparseIndexerLoss._teacher.
        try:
            from torchtitan.models.deepseek_v4 import compressor
        except ImportError:
            return None
        reference = getattr(compressor, "_sparse_indexer_teacher", None)
        return None if reference is None else inspect.unwrap(reference)

    def test_native_matches_torchtitan_batch_invariant_path(self):
        # Batch-invariant mode (and CPU) takes the fp32 einsum instead of the
        # fp32-output bmm; native follows torchtitan there too.
        reference = self.torchtitan_reference()
        if reference is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.models.deepseek_v4 import compressor

        patches = [
            mock.patch.object(m, "is_in_batch_invariant_mode", return_value=True)
            for m in (op, compressor)
        ]
        for case in [c for c in CASES if c[3]]:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            with self.subTest(case=case), patches[0], patches[1]:
                self.assert_bitwise(
                    forward_backward(type(self).NATIVE, primals, tangents, **kw),
                    forward_backward(reference, primals, tangents, **kw),
                )


if __name__ == "__main__":
    unittest.main()
