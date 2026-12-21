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
from torchtitan_kernels.interfaces import numerics, sparse_indexer_topk_teacher as op
from torchtitan_kernels.kernels.triton.sparse_indexer_topk_teacher import kernels

KERNEL = "torchtitan_kernels.interfaces.sparse_indexer_topk_teacher.sparse_indexer_topk_teacher"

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

    def unsupported_inputs(self, backend):
        # fp32 queries and keys (native's fp32 einsum), and an input that
        # requires grad (the teacher takes none).
        primals, _ = self.make_inputs(CASES[0])
        q_THD, cmp_k_SD = primals[:2]
        fp32 = [q_THD.float(), cmp_k_SD.float(), *primals[2:]]
        requires_grad = [q_THD.detach().requires_grad_(True), *primals[1:]]
        return [fp32, requires_grad]

    def test_triton_raises_in_batch_invariant_mode(self):
        # The kernel computes native's fp32-output bmm; batch-invariant mode
        # takes the fp32 einsum.
        primals, _ = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        for module in (numerics, kernels):
            with (
                self.subTest(module=module.__name__),
                mock.patch.object(
                    module, "is_in_batch_invariant_mode", return_value=True
                ),
            ):
                with self.assertRaises(ValueError):
                    self._op(*primals, backend="triton", **kw)

    def test_steps_bitwise(self):
        # A step gathers several chunks' keys at once and runs the chunk op's
        # kernel on its whole chunks in one launch (a token's head-sum order
        # doesn't depend on the chunk once the kernel takes it); the bmm
        # stays per chunk. Steps of 1, 2 and 3 chunks at every model's dims
        # match native, with a shorter last chunk.
        for model, dims in op.MODEL_DIMS.items():
            case = (700, model, 1, False)
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            want = forward_backward(type(self).NATIVE, primals, tangents, **kw)
            num_slots = primals[3].shape[1]
            token_bytes = num_slots * (dims["D"] * 2 + dims["H"] * 4)
            for chunks in (1, 2, 3):
                step_bytes = chunks * op.CHUNK_SIZE * token_bytes
                with (
                    self.subTest(model=model, chunks=chunks),
                    mock.patch.object(kernels, "STEP_BYTES", step_bytes),
                ):
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, tangents, backend="triton", **kw
                        ),
                        want,
                    )

    def test_tiny_inputs(self):
        # 1 to 5 tokens: no key-pool row (K = 0) for DeepSeek-V4 below R
        # tokens, and K of 1 to 5 for Kimi K3.1.
        for model in [m for m in op.MODEL_DIMS if "(TP" not in m]:
            for num_tokens in (1, 3, 5):
                case = (num_tokens, model, 1, False)
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                with self.subTest(model=model, tokens=num_tokens):
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, tangents, backend="triton", **kw
                        ),
                        forward_backward(type(self).NATIVE, primals, tangents, **kw),
                    )

    def test_nonfinite_inputs(self):
        # inf and NaN queries and keys, an infinite LSE, a token whose slots
        # are all invalid, and repeated and negative pool rows: bitwise.
        for model in [m for m in op.MODEL_DIMS if "(TP" not in m]:
            case = (300, model, 2, True)
            primals, tangents = self.make_inputs(case)
            q_THD, cmp_k_SD, topk_TK, gather_TK, lse_TH, _ = primals
            inf, nan = float("inf"), float("nan")
            q_THD[200, 0, :3] = torch.tensor([inf, -inf, nan])
            cmp_k_SD[1, 5] = nan
            cmp_k_SD[2, 7] = -inf
            lse_TH[210, 1] = inf
            lse_TH[211, 2] = -inf
            topk_TK[220] = -1
            gather_TK[230, :4] = torch.tensor([1, 1, 2, -1])
            topk_TK[230, :4] = torch.tensor([0, 0, 1, 0])
            kw = self.scalars(case)
            with self.subTest(model=model):
                self.assert_bitwise(
                    forward_backward(
                        self._op, primals, tangents, backend="triton", **kw
                    ),
                    forward_backward(type(self).NATIVE, primals, tangents, **kw),
                )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _sparse_indexer_teacher runs the default backend
        # (triton) inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.compressor import _sparse_indexer_teacher

        triton = op._triton_sparse_indexer_topk_teacher
        for case in [c for c in CASES if c[3]]:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            with (
                self.subTest(case=case),
                mock.patch.object(
                    op, "_triton_sparse_indexer_topk_teacher", wraps=triton
                ) as spy,
            ):
                with override_kernels({"sparse_indexer_topk_teacher": KERNEL}):
                    got = forward_backward(
                        _sparse_indexer_teacher, primals, tangents, **kw
                    )
                spy.assert_called_once()
                self.assert_bitwise(
                    got,
                    forward_backward(
                        inspect.unwrap(_sparse_indexer_teacher),
                        primals,
                        tangents,
                        **kw,
                    ),
                )

    def test_override_kernels_sparse_indexer_loss_teacher(self):
        # The module-level check: SparseIndexerLoss._teacher (the gather
        # indices from the attention metadata, then the override point) with
        # the kernel is bitwise with torchtitan's own, for packed documents
        # with padding at every flavor's dims.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.attention import (
            DeepSeekV4CompressedSparseAttentionMetadata,
        )
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

        triton = op._triton_sparse_indexer_topk_teacher
        for model, dims in op.MODEL_DIMS.items():
            num_tokens, num_docs = 1000, 3
            case = (num_tokens, model, num_docs, True)
            q_THD, cmp_k_SD, topk_TK, _, lse_TH, padding_T = self.make_inputs(case)[0]
            kw = self.scalars(case)
            loss = SparseIndexerLoss.Config(
                coeff=1.0,
                softmax_scale=kw["softmax_scale"],
                num_heads=dims["H"],  # one rank: its heads are all heads
                compress_ratio=dims["R"],
                chunk_size=kw["chunk_size"],
            ).build()
            cuts = doc_cuts(num_tokens, num_docs)
            cu_T = torch.tensor(cuts, device="cuda", dtype=torch.int32)
            cu_S = torch.nn.functional.pad(
                (torch.diff(cu_T) // dims["R"]).cumsum(0, dtype=torch.int32), (1, 0)
            )
            empty = torch.empty(0, dtype=torch.int32, device="cuda")
            meta = DeepSeekV4CompressedSparseAttentionMetadata(
                cu_seq_q=cu_T,
                cu_seq_k=cu_T,
                max_q=int(torch.diff(cu_T).max()),
                max_k=int(torch.diff(cu_T).max()),
                window_size=(-1, -1),
                cu_seq_compressed=cu_S,
                group_start=empty,
                group_first=torch.empty(0, dtype=torch.bool, device="cuda"),
            )
            args = (q_THD, cmp_k_SD, topk_TK, lse_TH, meta, padding_T)
            with (
                self.subTest(model=model),
                mock.patch.object(
                    op, "_triton_sparse_indexer_topk_teacher", wraps=triton
                ) as spy,
            ):
                with override_kernels({"sparse_indexer_topk_teacher": KERNEL}):
                    got = loss._teacher(*args)
                spy.assert_called_once()
                self.assert_bitwise([got], [loss._teacher(*args)])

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
