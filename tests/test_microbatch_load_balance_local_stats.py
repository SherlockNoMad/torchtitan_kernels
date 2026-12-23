# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.microbatch_load_balance_local_stats``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from ticket_graphs import (
    check_new_pool_ordered_across_streams,
    check_tickets_in_cuda_graphs,
)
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
] + [
    # The forward's other launch shapes (kernels._chains_config): one
    # program over 4 chains taking 32 steps per load, a program per chain
    # with 16 or 32, a program per ATen CTA, and the two kernels past
    # _CHAINS_MAX_CTAS.
    (100, "DeepSeek-V3 16B", True),
    (40, "DeepSeek-V3 236B", True),
    (1000, "DeepSeek-V3 671B", True),
    *((1024, model, False) for model in op.MODEL_DIMS),
    (2048, "DeepSeek-V3 16B", True),
    (32768, "DeepSeek-V3 16B", False),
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
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too.
        (scores_TE, routing_map_TE, padding_mask_T), tangents = self.make_inputs(
            (256, "DeepSeek-V3 671B", True)
        )
        native = op.native_microbatch_load_balance_local_stats
        num_tokens, num_experts = scores_TE.shape
        # The same values one fp32 past a 16-byte boundary: native's vector
        # loads shift there.
        unaligned_TE = torch.empty(
            num_tokens * num_experts + 1, device="cuda", dtype=scores_TE.dtype
        )[1:].view(num_tokens, num_experts)
        unaligned_TE.copy_(scores_TE.detach())
        for name, primals, uses_native in [
            ("model case", [scores_TE, routing_map_TE, padding_mask_T], False),
            ("no padding", [scores_TE, routing_map_TE, None], False),
            (
                "E no model uses",
                [scores_TE[:, :96], routing_map_TE[:, :96], padding_mask_T],
                True,
            ),
            (
                "bf16 scores",
                [scores_TE.bfloat16(), routing_map_TE, padding_mask_T],
                True,
            ),
            (
                "scores [E, T] in memory",
                [scores_TE.t().contiguous().t(), routing_map_TE, padding_mask_T],
                True,
            ),
            (
                "unaligned scores",
                [unaligned_TE.requires_grad_(True), routing_map_TE, padding_mask_T],
                True,
            ),
        ]:
            num_experts = primals[0].shape[1]
            grads = [None, tangents[1][:num_experts].to(primals[0].dtype)]
            with self.subTest(name), mock.patch.object(
                op, "native_microbatch_load_balance_local_stats", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, grads, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, grads))

    def test_forward_in_cuda_graphs(self):
        # The forward's ticket counters (kernels._tickets, a TicketPool) in
        # CUDA graphs, on several streams, and a new pool's first calls on two
        # streams (tests/ticket_graphs.py).
        from torchtitan_kernels.kernels.triton.microbatch_load_balance_local_stats import (
            kernels,
        )

        native = op.native_microbatch_load_balance_local_stats
        # A program per chain of ATen's one CTA, and a program per CTA: both
        # take a ticket.
        for case in [(256, "DeepSeek-V3 236B", True), (2048, "DeepSeek-V3 16B", True)]:
            sets = []
            for seed in range(3):
                primals, _ = self.make_inputs(case, seed=seed)
                sets.append([primals[0].detach(), *primals[1:]])
            with self.subTest(case), torch.no_grad():
                wants = [list(native(*x)) for x in sets]
            with self.subTest(case):
                check_tickets_in_cuda_graphs(
                    self,
                    kernels,
                    "_tickets",
                    lambda x: list(self._op(*x, backend="triton")),
                    sets,
                    wants,
                )
                check_new_pool_ordered_across_streams(
                    self,
                    kernels,
                    "_tickets",
                    lambda x: list(self._op(*x, backend="triton")),
                    sets,
                    wants,
                )

    def torchtitan_reference(self):
        from torchtitan.models.common.moe.moe import (
            _microbatch_load_balance_local_stats,
        )

        return inspect.unwrap(_microbatch_load_balance_local_stats)


if __name__ == "__main__":
    unittest.main()
