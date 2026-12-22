# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_teacher``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import sparse_indexer_teacher as op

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


def make_primals(num_tokens, num_heads, num_slots, softmax_scale):
    """Logits, LSE and valid slots of one query chunk."""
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
    return [logits_THK, attn_lse_TH, valid_TK]


class TestSparseIndexerTeacher(OpContract, unittest.TestCase):
    OP = staticmethod(op.sparse_indexer_teacher)
    NATIVE = staticmethod(op.native_sparse_indexer_teacher)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # One query chunk.
        return (min(num_tokens, 128), model)

    def make_inputs(self, case, seed=0):
        num_tokens, model = case
        dims = op.MODEL_DIMS[model]
        torch.manual_seed(seed)
        primals = make_primals(num_tokens, dims["H"], dims["K"], SOFTMAX_SCALES[model])
        # The teacher runs without gradient.
        return primals, [None]

    def scalars(self, case):
        _, model = case
        return dict(
            softmax_scale=SOFTMAX_SCALES[model], num_heads=op.MODEL_DIMS[model]["H"]
        )

    def test_triton_falls_back_to_native(self):
        # The models' chunks run the kernel; inputs it doesn't take (K % 4 !=
        # 0, T x K < 128, more than 256 heads, non-contiguous logits, logits
        # or an LSE that require grad) run native, through the triton backend
        # too.
        native = op.native_sparse_indexer_teacher
        cases = [
            (self.make_inputs(case)[0], self.scalars(case), False)
            for case in CASES[::3]
        ]
        scale = 512**-0.5
        for t, h, k in [(37, 64, 510), (1, 64, 64), (17, 264, 128)]:
            primals = make_primals(t, h, k, scale)
            cases.append((primals, dict(softmax_scale=scale, num_heads=h), True))
        logits_THK, attn_lse_TH, valid_TK = make_primals(37, 64, 512, scale)
        kw = dict(softmax_scale=scale, num_heads=64)
        transposed = logits_THK.transpose(0, 1).contiguous().transpose(0, 1)
        cases.append(([transposed, attn_lse_TH, valid_TK], kw, True))
        requires_grad = logits_THK.clone().requires_grad_(True)
        cases.append(([requires_grad, attn_lse_TH, valid_TK], kw, True))
        lse_requires_grad = attn_lse_TH.clone().requires_grad_(True)
        cases.append(([logits_THK, lse_requires_grad, valid_TK], kw, True))
        for i, (primals, kw, uses_native) in enumerate(cases):
            with self.subTest(case=i), mock.patch.object(
                op, "native_sparse_indexer_teacher", wraps=native
            ) as spy:
                got = self._op(*primals, backend="triton", **kw)
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise([got.detach()], [native(*primals, **kw).detach()])

    def test_triton_masked_blocks(self):
        # The models' chunks fill every step of 4 x warps heads and every
        # block of 128 slots; these shapes leave a partial block (K = 1000),
        # a partial step (H = 100) or both, and run the kernel bitwise.
        native = op.native_sparse_indexer_teacher
        scale = 512**-0.5
        for t, h, k in [(37, 96, 1000), (37, 100, 2048), (37, 100, 1000)]:
            primals = make_primals(t, h, k, scale)
            kw = dict(softmax_scale=scale, num_heads=h)
            with self.subTest(t=t, h=h, k=k), mock.patch.object(
                op, "native_sparse_indexer_teacher", wraps=native
            ) as spy:
                got = self._op(*primals, backend="triton", **kw)
                self.assertFalse(spy.called)
                self.assert_bitwise([got.detach()], [native(*primals, **kw).detach()])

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
