# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.microbatch_load_balance_local_stats``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import microbatch_load_balance_local_stats as op

# Each flavor's router: (top_k, score function).
ROUTERS = {
    "DeepSeek-V3 16B": (6, torch.sigmoid),
    "DeepSeek-V3 236B": (6, lambda gate_TE: gate_TE.softmax(-1)),
    "DeepSeek-V3 671B": (8, torch.sigmoid),
}

# (num_tokens, model, padded): every model at a few token counts, with and
# without padding.
CASES = [
    (t, model, padded)
    for model in op.MODEL_DIMS
    for t, padded in ((256, True), (256, False), (129, True), (2, True))
]


class TestMicrobatchLoadBalanceLocalStats(OpContract, unittest.TestCase):
    OP = staticmethod(op.microbatch_load_balance_local_stats)
    NATIVE = staticmethod(op.native_microbatch_load_balance_local_stats)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, True)

    def make_inputs(self, case, seed=0):
        num_tokens, model, padded = case
        num_experts = op.MODEL_DIMS[model]["E"]
        top_k, score_func = ROUTERS[model]
        torch.manual_seed(seed)
        gate_TE = torch.randn(num_tokens, num_experts, device="cuda")
        scores_TE = score_func(gate_TE).requires_grad_(True)
        # The router picks the top-k of the scores plus the expert bias.
        bias_E = torch.randn(num_experts, device="cuda") / 4
        expert_ids_TK = (scores_TE.detach() + bias_E).topk(top_k, dim=-1).indices
        routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
            -1, expert_ids_TK, True
        )
        padding_mask_T = None
        if padded:
            # Packed microbatches pad at the end.
            padding_mask_T = torch.zeros(num_tokens, device="cuda", dtype=torch.bool)
            padding_mask_T[-max(1, num_tokens // 8) :] = True
            routing_map_TE = routing_map_TE & ~padding_mask_T.unsqueeze(-1)
        # The counts take no gradient.
        grad_prob_sums_E = torch.randn(num_experts, device="cuda")
        return [scores_TE, routing_map_TE, padding_mask_T], [None, grad_prob_sums_E]

    def unsupported_inputs(self, backend):
        # E no model uses, bf16 scores, scores [E, T] in memory, and scores one
        # fp32 past a 16-byte boundary (native's vector loads shift there): the
        # triton kernels don't take them.
        (scores_TE, routing_map_TE, padding_mask_T), _ = self.make_inputs(
            (256, "DeepSeek-V3 671B", True)
        )
        unaligned_TE = scores_TE.new_empty(scores_TE.numel() + 1)[1:]
        unaligned_TE = unaligned_TE.view_as(scores_TE).copy_(scores_TE.detach())
        return [
            [scores_TE[:, :96], routing_map_TE[:, :96], padding_mask_T],
            [scores_TE.bfloat16(), routing_map_TE, padding_mask_T],
            [scores_TE.t().contiguous().t(), routing_map_TE, padding_mask_T],
            [unaligned_TE, routing_map_TE, padding_mask_T],
        ]

    def torchtitan_reference(self):
        from torchtitan.models.common.moe.moe import (
            _microbatch_load_balance_local_stats,
        )

        return inspect.unwrap(_microbatch_load_balance_local_stats)


if __name__ == "__main__":
    unittest.main()
