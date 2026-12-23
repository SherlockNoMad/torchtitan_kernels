# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_topk_scores``."""

import functools
import inspect
import unittest
from unittest import mock

import torch

from contract import as_tuple, forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import sparse_indexer_topk_scores as op

KERNEL = (
    "torchtitan_kernels.interfaces.sparse_indexer_topk_scores"
    ".sparse_indexer_topk_scores"
)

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


def grads_with_other_uses(fn, primals, tangents, others, **kwargs):
    """The gradient of every float primal when each is also used outside
    ``fn``, as model inputs are: the loss adds ``sum(primal * other)``, so
    autograd adds the primal's gradient from ``fn`` to ``other``. A backend is
    bitwise in the model only if those sums match native's too, i.e. if it
    hands autograd the same gradient terms per primal. (tests/contract.py's
    helper on another branch, for primals that include indices.)"""
    primals = [p.detach().requires_grad_(p.is_floating_point()) for p in primals]
    diff = [p for p in primals if p.requires_grad]
    outputs = as_tuple(fn(*primals, **kwargs))
    loss = sum((o.float() * t.float()).sum() for o, t in zip(outputs, tangents))
    loss = loss + sum((p.float() * x.float()).sum() for p, x in zip(diff, others))
    return list(torch.autograd.grad(loss, diff))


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

    def unsupported_inputs(self, backend):
        primals, _ = self.make_inputs(CASES[0])
        idx_q, idx_k, idx_w, topk, gather = primals
        few = [idx_q[:6], idx_k, idx_w[:6], topk[:6, :512], gather[:6, :512]]
        return [
            [idx_q.float(), idx_k.float(), idx_w.float(), topk, gather],
            [idx_q, idx_k, idx_w, topk.long(), gather.long()],
            [idx_q.transpose(0, 1).contiguous().transpose(0, 1), idx_k, idx_w]
            + [topk, gather],
            [idx_q, idx_k[:0], idx_w, topk, gather],
            # At most 3072 slots: ATen sums them with another kernel.
            [p.detach().contiguous() for p in few],
            [p.cpu() for p in primals],
        ]

    def test_triton_bitwise_at_other_slot_counts(self):
        # A microbatch whose longest document is shorter than index_topk *
        # compress_ratio selects fewer slots: the gather runs its kernels
        # and sparse_indexer_scores its native ops, still bitwise.
        for dims in [
            {"H": 64, "D": 128, "K": 256, "R": 4},
            {"H": 32, "D": 128, "K": 300, "R": 1},
        ]:
            case = (1000, dims, 4096)
            primals, tangents = self.make_inputs(case)
            with self.subTest(dims=dims):
                self.assert_bitwise(
                    forward_backward(self._op, primals, tangents, backend="triton"),
                    forward_backward(self.NATIVE, primals, tangents),
                )

    def test_triton_bitwise_in_deterministic_mode(self):
        # Under deterministic algorithms ATen sums the key gradient as
        # float-float pairs instead, and the triton backend does too: rows of
        # at most 32 runs (the 256-token cases) add them in order, longer
        # ones (4096 tokens) in 32 lanes and a tree. Queries scaled by 2^-12
        # to 2^12 per token spread the slot gradients' magnitudes, where
        # float32 sums round differently.
        flash = "DeepSeek-V4 deepseek_v4_flash"
        cases = [*CASES[::3], model_case(flash, op.MODEL_DIMS[flash], 4096)]
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            for case in cases:
                primals, tangents = self.make_inputs(case)
                idx_q = primals[0]
                with torch.no_grad():
                    exponent_T11 = torch.randint_like(idx_q[:, :1, :1], -12, 13)
                    idx_q.mul_(torch.exp2(exponent_T11))
                with self.subTest(case=case):
                    self.assert_bitwise(
                        forward_backward(self._op, primals, tangents, backend="triton"),
                        forward_backward(self.NATIVE, primals, tangents),
                    )
        finally:
            torch.use_deterministic_algorithms(False)

    def test_triton_nonfinite(self):
        # Infinite and NaN queries, keys and tangents, NaN payloads included:
        # the GEMMs are native's, and the key gradient's adds are ATen's.
        inf, nan = float("inf"), float("nan")
        for case in CASES[::3]:
            primals, (grad_TK,) = self.make_inputs(case)
            idx_q, idx_k, idx_w, topk, gather = primals
            with torch.no_grad():
                idx_q[3, 0, :2] = torch.tensor([inf, nan])
                idx_k[int(gather[5, 0])] = -inf
                idx_k[int(gather[6, 1]), 7] = nan
                idx_w[8, 1] = inf
                grad_TK[9, :2] = torch.tensor([inf, nan])
            want = forward_backward(self.NATIVE, primals, [grad_TK])
            with self.subTest(case=case):
                self.assert_bitwise(
                    forward_backward(self._op, primals, [grad_TK], backend="triton"),
                    want,
                )

    def test_gradients_add_to_other_uses_as_native(self):
        # Native reads each input in one op (the einsum, F.embedding, the
        # weighting), so autograd gets one gradient per input, as from the
        # triton backend; with other uses of each input too, the totals are
        # bitwise.
        triton = functools.partial(op.sparse_indexer_topk_scores, backend="triton")
        for case in CASES[::3]:  # one per model
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                torch.manual_seed(1)
                others = [torch.randn_like(p) for p in primals[:3]]
                self.assert_bitwise(
                    grads_with_other_uses(triton, primals, tangents, others),
                    grads_with_other_uses(self.NATIVE, primals, tangents, others),
                )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _sparse_indexer_topk_scores runs the default backend
        # (triton) inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.compressor import (
            _sparse_indexer_topk_scores,
        )

        for case in CASES[::3]:
            primals, tangents = self.make_inputs(case)
            triton = op._triton_sparse_indexer_topk_logits
            with (
                self.subTest(case=case),
                mock.patch.object(
                    op, "_triton_sparse_indexer_topk_logits", wraps=triton
                ) as spy,
            ):
                with override_kernels({"sparse_indexer_topk_scores": KERNEL}):
                    got = forward_backward(
                        _sparse_indexer_topk_scores, primals, tangents
                    )
                spy.assert_called_once()
                self.assert_bitwise(
                    got,
                    forward_backward(
                        inspect.unwrap(_sparse_indexer_topk_scores), primals, tangents
                    ),
                )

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
