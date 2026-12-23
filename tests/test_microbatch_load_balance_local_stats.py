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
        # The forward's ticket counters (kernels._tickets): each launch in
        # flight has its own (a call captured in a graph its own slot of the
        # pool, made outside the capture; each stream's eager calls theirs),
        # and each is zero again after each launch. Graphs captured on
        # streams the op never ran on, replayed many times on new inputs,
        # with two calls in one graph, a graph captured before the pool
        # exists, and eager calls on two streams at once all match native.
        from torchtitan_kernels.kernels.triton.microbatch_load_balance_local_stats import (
            kernels,
        )

        native = op.native_microbatch_load_balance_local_stats
        real_tickets = kernels._tickets
        # A program per chain of ATen's one CTA, and a program per CTA: both
        # take a ticket.
        for case in [(256, "DeepSeek-V3 236B", True), (2048, "DeepSeek-V3 16B", True)]:
            sets = []
            for seed in range(4):
                primals, _ = self.make_inputs(case, seed=seed)
                primals[0] = primals[0].detach()
                sets.append(primals)
            counters = []

            def tickets(device, counters=counters):
                counter = real_tickets(device)
                counters.append(counter)
                return counter

            with (
                self.subTest(case),
                torch.no_grad(),
                mock.patch.object(kernels, "_tickets", tickets),
            ):
                wants = [native(*primals) for primals in sets]
                # Each call's inputs: static copies the graphs read.
                a, b = ([x.clone() for x in sets[0]] for _ in range(2))
                graphs = []
                with mock.patch.dict(kernels._TICKET_POOLS, clear=True):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                        got_a = self._op(*a, backend="triton")
                    graphs.append((graph, got_a, None))
                self._op(*a, backend="triton")  # makes the pool if needed
                pool = kernels._TICKET_POOLS[a[0].device][0]
                first = len(counters)
                for _ in range(2):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                        got_a = self._op(*a, backend="triton")
                        got_b = self._op(*b, backend="triton")
                    graphs.append((graph, got_a, got_b))
                streams = [torch.cuda.Stream(), torch.cuda.Stream()]
                for i in range(12):
                    j, k = i % 4, (i + 1) % 4
                    for graph, got_a, got_b in graphs:
                        for x, y in zip(a + b, sets[j] + sets[k]):
                            x.copy_(y)
                        graph.replay()
                        self.assert_bitwise(got_a, wants[j])
                        if got_b is not None:
                            self.assert_bitwise(got_b, wants[k])
                    torch.cuda.synchronize()
                    outs = []
                    for stream, inputs in zip(streams, (sets[j], sets[k])):
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            outs.append(self._op(*inputs, backend="triton"))
                    torch.cuda.synchronize()
                    self.assert_bitwise(outs[0], wants[j])
                    self.assert_bitwise(outs[1], wants[k])
                    # Each counter is zero after its launches.
                    self.assertEqual(torch.count_nonzero(pool).item(), 0)
                    self.assertEqual(counters[0].item(), 0)
                # The 4 captured calls and the 2 streams' eager calls: 6
                # slots of the pool, none shared.
                slots = {c.data_ptr() for c in counters[first:]}
                self.assertEqual(len(slots), 6)
                for c in counters[first:]:
                    self.assertEqual(
                        c.untyped_storage().data_ptr(),
                        pool.untyped_storage().data_ptr(),
                    )

    def torchtitan_reference(self):
        from torchtitan.models.common.moe.moe import (
            _microbatch_load_balance_local_stats,
        )

        return inspect.unwrap(_microbatch_load_balance_local_stats)


if __name__ == "__main__":
    unittest.main()
