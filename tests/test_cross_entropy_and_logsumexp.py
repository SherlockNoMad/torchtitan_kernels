# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.cross_entropy_and_logsumexp``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from test_cross_entropy_loss import FP32_LOGITS, make_labels
from torchtitan_kernels.interfaces import cross_entropy_and_logsumexp as op
from torchtitan_kernels.kernels.inductor_triton.cross_entropy_and_logsumexp import (
    REGION,
)

# (num_tokens, dims, logits dtype): every vocab at a few token counts, then
# shapes no model uses.
CASES = [
    (t, dims, torch.float32 if model in FP32_LOGITS else torch.bfloat16)
    for model, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
] + [(300, {"V": 50257}, torch.bfloat16), (7, {"V": 3}, torch.float32)]


class TestCrossEntropyAndLogsumexp(OpContract, unittest.TestCase):
    OP = staticmethod(op.cross_entropy_and_logsumexp)
    NATIVE = staticmethod(op.native_cross_entropy_and_logsumexp)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (
            num_tokens,
            dims,
            torch.float32 if model in FP32_LOGITS else torch.bfloat16,
        )

    def make_inputs(self, case, seed=0):
        num_tokens, dims, dtype = case
        torch.manual_seed(seed)
        pred_TV = (
            torch.randn(num_tokens, dims["V"], device="cuda", dtype=dtype)
            .mul_(4)
            .requires_grad_(True)
        )
        labels_T = make_labels(num_tokens, dims["V"])
        # The summed loss is divided by the step's token count; the z-loss
        # sum(lse ** 2) sends lse a gradient proportional to lse.
        grad_ce = torch.rand((), device="cuda") / num_tokens
        grad_lse_T = torch.randn(num_tokens, device="cuda") / num_tokens
        return [pred_TV, labels_T], [grad_ce, grad_lse_T]

    def torchtitan_reference(self):
        from torchtitan.components.loss import cross_entropy_and_logsumexp

        return inspect.unwrap(cross_entropy_and_logsumexp)

    def unsupported_inputs(self, backend):
        pred_TV, labels_T = self.make_inputs((64, {"V": 1000}, torch.bfloat16))[0]
        return [
            [pred_TV.half(), labels_T],
            [pred_TV.t().contiguous().t(), labels_T],  # column-major logits
            [pred_TV, labels_T.int()],
            # Inductor compiles each symbolic size as >= 2.
            [pred_TV[:1], labels_T[:1]],
        ]

    def test_specializations(self):
        # Shapes only: meta tensors. Past 2^31 - 1 logits the int32
        # specializations' guards fail and the int64 ones run, up to 1M tokens;
        # the pinned vocabs run their own pair, other vocabs that aren't
        # multiples of 16 the any_vocab ones, and vocabs below 8 the
        # small_vocab ones.
        for num_tokens, vocab_size, dtype, name in [
            (8192, 248320, torch.bfloat16, "bf16"),
            (16384, 248320, torch.bfloat16, "bf16_int64_indexing"),
            (2**20, 248320, torch.bfloat16, "bf16_int64_indexing"),
            (300, 50257, torch.bfloat16, "bf16_any_vocab"),
            (2**20, 50257, torch.bfloat16, "bf16_any_vocab_int64_indexing"),
            (2**20, 8, torch.bfloat16, "bf16_any_vocab"),
            (2**20, 7, torch.bfloat16, "bf16_small_vocab"),
            (8192, 202048, torch.float32, "fp32"),
            (2**20, 202048, torch.float32, "fp32_int64_indexing"),
            (8192, 50257, torch.float32, "fp32_any_vocab"),
            (2**20, 50257, torch.float32, "fp32_any_vocab_int64_indexing"),
            (16384, 102400, torch.bfloat16, "bf16_vocab_102400"),
            (32768, 102400, torch.bfloat16, "bf16_vocab_102400_int64_indexing"),
            (8192, 163840, torch.bfloat16, "bf16_vocab_163840"),
            (2**20, 163840, torch.bfloat16, "bf16_vocab_163840_int64_indexing"),
            (8192, 200058, torch.float32, "fp32_vocab_200058"),
            (2**20, 200058, torch.float32, "fp32_vocab_200058_int64_indexing"),
            (2**20, 7, torch.float32, "fp32_small_vocab"),
        ]:
            with self.subTest(num_tokens=num_tokens, vocab_size=vocab_size):
                pred_TV = torch.empty(
                    num_tokens, vocab_size, device="meta", dtype=dtype
                )
                labels_T = torch.empty(num_tokens, device="meta", dtype=torch.int64)
                self.assertEqual(REGION.specialization([pred_TV, labels_T]), name)

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's reductions add in their own order. The loss
        # and the logsumexp agree to 1.1e-7 and fp32 gradients to 4.5e-6
        # relative; bf16 gradients round the same fp32 values to bf16, so a
        # few differ by one bf16 step.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    op.cross_entropy_and_logsumexp,
                    primals,
                    tangents,
                    backend="inductor_triton",
                )
                want = forward_backward(
                    op.native_cross_entropy_and_logsumexp, primals, tangents
                )
                for g, w in zip(got, want, strict=True):
                    # Relative per entry: the gradients are mostly tiny
                    # probabilities. One bf16 step is up to 2^-7 relative.
                    rtol = 1e-2 if w.dtype == torch.bfloat16 else 1e-5
                    torch.testing.assert_close(g, w, rtol=rtol, atol=0)


if __name__ == "__main__":
    unittest.main()
