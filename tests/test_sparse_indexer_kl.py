# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_kl``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import sparse_indexer_kl as op
from torchtitan_kernels.kernels.inductor_triton.sparse_indexer_kl import REGION

# (num_tokens, dims, mass_weighted): every model's dims at a few token counts,
# with the default (unweighted) KL, and once mass weighted.
CASES = [
    (t, dims, mass_weighted)
    for dims in op.MODEL_DIMS.values()
    for t, mass_weighted in ((256, False), (256, True), (129, False), (2, False))
]


class TestSparseIndexerKl(OpContract, unittest.TestCase):
    OP = staticmethod(op.sparse_indexer_kl)
    NATIVE = staticmethod(op.native_sparse_indexer_kl)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, False)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, mass_weighted = case
        num_slots = dims["K"]
        torch.manual_seed(seed)
        # Usable slots first: early tokens of a document have fewer candidates.
        num_usable_T = torch.randint(num_slots + 1, (num_tokens,), device="cuda")
        num_usable_T[0] = num_slots
        usable_TK = torch.arange(num_slots, device="cuda") < num_usable_T[:, None]
        # Packed microbatches pad at the end; padding tokens still select slots.
        padding_T = torch.zeros(num_tokens, device="cuda", dtype=torch.bool)
        padding_T[-max(1, num_tokens // 8) :] = True
        # The bf16 indexer scores, upcast; -inf in unusable slots.
        logits_TK = (
            torch.randn(num_tokens, num_slots, device="cuda", dtype=torch.bfloat16)
            .float()
            .masked_fill(~usable_TK, -torch.inf)
            .requires_grad_(True)
        )
        slot_valid_TK = torch.isfinite(logits_TK.detach()) & ~padding_T[:, None]
        # The teacher: each token's compressed attention mass (below 1) spread
        # over its valid slots, some of which underflow to 0.
        p_TK = torch.rand(num_tokens, num_slots, device="cuda") * slot_valid_TK
        p_TK[torch.rand_like(p_TK) < 1 / 16] = 0.0
        mass_T1 = torch.rand(num_tokens, 1, device="cuda")
        tiny = torch.finfo(torch.float32).tiny
        p_TK = p_TK / p_TK.sum(-1, keepdim=True).clamp_min(tiny) * mass_T1
        t_TK = p_TK / p_TK.sum(dim=-1, keepdim=True).clamp_min(tiny)
        # The summed loss is divided by the step's token count.
        grad_loss = torch.rand((), device="cuda") / num_tokens
        # The unweighted KL doesn't read p_TK; the kernels take None for it.
        p_TK = p_TK if mass_weighted else None
        return [p_TK, t_TK, logits_TK, slot_valid_TK], [grad_loss]

    def scalars(self, case):
        _, _, mass_weighted = case
        return dict(mass_weighted=mass_weighted)

    def unsupported_inputs(self, backend):
        p_TK, t_TK, logits_TK, slot_valid_TK = self.make_inputs(CASES[0])[0]
        return [
            [p_TK, t_TK.double(), logits_TK.double(), slot_valid_TK],
            [p_TK, t_TK, logits_TK, slot_valid_TK.int()],
            [p_TK, t_TK, logits_TK.t().contiguous().t(), slot_valid_TK],
            # Inductor compiles each symbolic size as >= 2.
            [p_TK, t_TK[:1], logits_TK[:1], slot_valid_TK[:1]],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens Kimi K3.1's 2048 slots
        # span 2^31 elements, past the int32 guards.
        num_tokens, num_slots = 2**20, 2048
        # The unweighted KL doesn't read p_TK: the interface passes None.
        primals = [None] + [
            torch.empty(num_tokens, num_slots, device="meta") for _ in range(2)
        ]
        primals.append(
            torch.empty(num_tokens, num_slots, device="meta", dtype=torch.bool)
        )
        spec = REGION.specialization(primals, mass_weighted=False)
        self.assertEqual(spec, "fp32_int64_indexing")

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's sums (each token's softmax, the loss over
        # every slot) add in their own order. The loss agrees to fp32
        # rounding; the gradient, relative to its largest entry.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got_kl, got_grad = forward_backward(
                    self._op, primals, tangents, backend="inductor_triton", **kw
                )
                want_kl, want_grad = forward_backward(
                    self.NATIVE, primals, tangents, **kw
                )
                torch.testing.assert_close(got_kl, want_kl, rtol=1e-5, atol=0)
                atol = 1e-6 * want_grad.abs().max().item()
                torch.testing.assert_close(got_grad, want_grad, rtol=1.3e-6, atol=atol)

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

        return inspect.unwrap(SparseIndexerLoss._logged_kl)


if __name__ == "__main__":
    unittest.main()
