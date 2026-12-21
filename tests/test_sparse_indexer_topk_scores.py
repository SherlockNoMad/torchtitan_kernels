# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_topk_scores``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import sparse_indexer_topk_scores as op

# Each flavor's training context: DeepSeek-V4 packs documents of up to 4096
# tokens; Kimi K3.1's context (1M) is longer than any microbatch.
CONTEXT = {
    "DeepSeek-V4 deepseek_v4_flash": 4096,
    "DeepSeek-V4 deepseek_v4_pro": 4096,
    "Kimi K3.1 Kimi-K3.1-Pro": None,
}


def model_case(model, dims, num_tokens):
    return (num_tokens, dims, CONTEXT[model])


# (num_tokens, dims, context): every model at a few token counts, each with
# more than 3072 slots (ATen sums fewer with another kernel).
CASES = [
    model_case(model, dims, t)
    for model, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 7)
]


def make_selections(num_tokens, num_slots, ratio, context, *, device="cuda"):
    """``(topk_indices, gather_indices, pool_rows)`` as ``InnerIndexer`` makes
    them, for ``num_tokens`` tokens of documents of ``context`` tokens (one
    document if None).

    The tokens are the last ``num_tokens`` of their documents (all of them
    from a document's start when there are more), as a context-parallel rank
    holds a slice of a sequence: every document has at least ``num_slots *
    ratio`` tokens, so a late token selects all ``num_slots`` slots. A token
    at document position p has ``(p + 1) // ratio`` candidate compressed rows
    of its document and selects ``min(num_slots, candidates)`` distinct ones,
    in random order, then -1. Each selection's pool row is its document's
    offset plus the selection; padding slots gather row 0.
    """
    doc_len = max(num_slots * ratio, context or num_tokens)
    if num_tokens <= doc_len:  # the last tokens of one document
        pos_T = torch.arange(doc_len - num_tokens, doc_len, device=device)
        doc_T = torch.zeros(num_tokens, dtype=torch.long, device=device)
    else:  # whole documents, the last one cut short
        pos_T = torch.arange(num_tokens, device=device) % doc_len
        doc_T = torch.arange(num_tokens, device=device) // doc_len
    num_docs = int(doc_T[-1]) + 1
    doc_rows = [doc_len // ratio] * num_docs
    if num_tokens > doc_len and num_tokens % doc_len:
        doc_rows[-1] = (num_tokens % doc_len) // ratio
    offset_D = torch.tensor([0] + doc_rows[:-1], device=device).cumsum(0)
    pool_rows = sum(doc_rows)
    num_cand_T = (pos_T + 1) // ratio
    num_valid_T = num_cand_T.clamp(max=num_slots)
    # Selection k of a token with n candidates and m = min(K, n) selections
    # is in [b_k, b_k+1), b_k = k * n // m: distinct rows spread over the
    # candidates.
    k = torch.arange(num_slots, device=device)
    n, m = num_cand_T[:, None], num_valid_T[:, None].clamp(min=1)
    lo_TK, hi_TK = k * n // m, (k + 1) * n // m
    sel_TK = lo_TK + torch.randint(1 << 30, lo_TK.shape, device=device) % (
        hi_TK - lo_TK
    ).clamp(min=1)
    valid_TK = k < num_valid_T[:, None]
    # Random order among the valid slots, padding last.
    order_TK = torch.rand(num_tokens, num_slots, device=device).masked_fill(
        ~valid_TK, 2.0
    )
    sel_TK = sel_TK.gather(1, order_TK.argsort(dim=1))
    topk_indices = sel_TK.masked_fill(~valid_TK, -1).int()
    gather_indices = (sel_TK + offset_D[doc_T, None]).masked_fill(~valid_TK, 0).int()
    return topk_indices, gather_indices, pool_rows


class TestSparseIndexerTopkScores(OpContract, unittest.TestCase):
    OP = staticmethod(op.sparse_indexer_topk_scores)
    NATIVE = staticmethod(op.native_sparse_indexer_topk_scores)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    # idx_k, the compressed-key pool, is shared by every token.
    NON_TOKEN_PRIMALS = (1,)

    def model_case(self, model, dims, num_tokens):
        return model_case(model, dims, num_tokens)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, context = case
        h, d, num_slots, ratio = dims["H"], dims["D"], dims["K"], dims["R"]
        torch.manual_seed(seed)
        topk_indices, gather_indices, pool_rows = make_selections(
            num_tokens, num_slots, ratio, context
        )
        kw = {"device": "cuda", "dtype": torch.bfloat16}
        # Hadamard-rotated queries and keys; the weights carry the softmax
        # scale and 1 / sqrt(H).
        idx_q = torch.randn(num_tokens, h, d, **kw)
        idx_k = torch.randn(pool_rows, d, **kw)
        idx_w = torch.randn(num_tokens, h, **kw).mul_((d * h) ** -0.5)
        primals = [p.requires_grad_(True) for p in (idx_q, idx_k, idx_w)]
        tangent_TK = torch.randn(num_tokens, num_slots, **kw)
        return primals + [topk_indices, gather_indices], [tangent_TK]

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#35 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.deepseek_v4.compressor import (
                _sparse_indexer_topk_scores,
            )
        except ImportError:
            return None
        return inspect.unwrap(_sparse_indexer_topk_scores)


if __name__ == "__main__":
    unittest.main()
