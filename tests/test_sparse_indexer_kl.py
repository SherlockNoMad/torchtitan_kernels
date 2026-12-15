# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_kl``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import sparse_indexer_kl as op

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
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, False)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, _ = case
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
        return [p_TK, t_TK, logits_TK, slot_valid_TK], [grad_loss]

    def scalars(self, case):
        _, _, mass_weighted = case
        return dict(mass_weighted=mass_weighted)

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

        return inspect.unwrap(SparseIndexerLoss._logged_kl)


if __name__ == "__main__":
    unittest.main()
