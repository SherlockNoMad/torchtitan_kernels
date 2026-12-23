# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_kl``."""

import inspect
import itertools
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from ticket_graphs import (
    check_new_pool_ordered_across_streams,
    check_tickets_in_cuda_graphs,
)
from torchtitan_kernels.interfaces import sparse_indexer_kl as op

# (num_tokens, dims, mass_weighted): every model's dims at a few token counts,
# with the default (unweighted) KL, and once mass weighted. The
# one-program-per-row forward runs every K up to 128 tokens and K = 512 and
# 1024 up to 1024: at K = 2048, 99 tokens are CTAs of up to 4 rows (the last
# of 3), 37 one CTA with finishers and 17 one CTA without; at K = 512 and
# 1024, 256 is CTAs of 4 chunks, 129 (K = 1024) CTAs whose last chunk is
# partial, 99 and 37 one CTA with finishers and a partial last chunk, 17
# one CTA without finishers, 2 one chunk.
CASES = [
    (t, dims, mass_weighted)
    for dims in op.MODEL_DIMS.values()
    for t, mass_weighted in (
        (256, False),
        (256, True),
        (129, False),
        (99, False),
        (37, True),
        (17, False),
        (2, False),
    )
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

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (a
        # microbatch's smaller K) run native, through the triton backend too.
        native = op.native_sparse_indexer_kl
        for case, uses_native in [
            (CASES[0], False),
            ((129, {"K": 256}, False), True),
            ((129, {"K": 1536}, True), True),
        ]:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            with self.subTest(case=case), mock.patch.object(
                op, "native_sparse_indexer_kl", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_forward_in_cuda_graphs(self):
        # The forward's ticket counters (kernels._counters, a TicketPool) in
        # CUDA graphs, on several streams, and a new pool's first calls on two
        # streams (tests/ticket_graphs.py).
        from torchtitan_kernels.kernels.triton.sparse_indexer_kl import kernels

        flash = op.MODEL_DIMS["DeepSeek-V4 deepseek_v4_flash"]
        kimi = op.MODEL_DIMS["Kimi K3.1 Kimi-K3.1-Pro"]
        # One program per row (K = 512, and K = 2048 with finishers), the
        # fused K = 512 kernel, and K = 2048's CTAs of rows and block sums.
        for case in [
            (256, flash, False),
            (37, kimi, True),
            (2048, flash, False),
            (1000, kimi, False),
            (16384, kimi, False),
        ]:
            kw = self.scalars(case)
            sets = []
            for seed in range(3):
                primals, _ = self.make_inputs(case, seed=seed)
                sets.append([x.detach() for x in primals])
            label = dict(tokens=case[0], K=case[1]["K"])
            with self.subTest(**label), torch.no_grad():
                wants = [[op.native_sparse_indexer_kl(*x, **kw)] for x in sets]
            with self.subTest(**label):
                check_tickets_in_cuda_graphs(
                    self,
                    kernels,
                    "_counters",
                    lambda x, kw=kw: [self._op(*x, backend="triton", **kw)],
                    sets,
                    wants,
                )
                check_new_pool_ordered_across_streams(
                    self,
                    kernels,
                    "_counters",
                    lambda x, kw=kw: [self._op(*x, backend="triton", **kw)],
                    sets,
                    wants,
                )

    def test_nonfinite_rows(self):
        # Rows with +inf, -inf or NaN logits in valid slots (one each, then
        # all three), and a row of all -inf: every bitwise backend matches
        # native byte for byte, NaN payloads included; the loss is NaN. Then
        # the same logits in invalid slots, which mask them: a finite loss.
        inf, nan = float("inf"), float("nan")
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        # 256 tokens, and 99 and 37 (the one-program-per-row forward, with
        # finishers at 37 tokens, and at 99 for K = 512 and 1024).
        for dims in op.MODEL_DIMS.values():
            for num_tokens, in_valid_slots in itertools.product(
                (256, 99, 37), (True, False)
            ):
                case = (num_tokens, dims, False)
                primals, tangents = self.make_inputs(case)
                p_TK, t_TK, logits_TK, slot_valid_TK = primals
                with torch.no_grad():
                    logits_TK[3, 5] = inf
                    logits_TK[4, 6] = -inf
                    logits_TK[5, 7] = nan
                    logits_TK[6, 8:11] = torch.tensor([inf, -inf, nan])
                    logits_TK[7] = -inf
                special_TK = torch.zeros_like(slot_valid_TK)
                special_TK[3, 5] = special_TK[4, 6] = special_TK[5, 7] = True
                special_TK[6, 8:11] = special_TK[7] = True
                if in_valid_slots:
                    slot_valid_TK |= special_TK
                else:
                    slot_valid_TK &= ~special_TK
                kw = self.scalars(case)
                want = forward_backward(type(self).NATIVE, primals, tangents, **kw)
                for backend in backends:
                    with self.subTest(dims=dims, valid=in_valid_slots, backend=backend):
                        got = forward_backward(
                            self._op, primals, tangents, backend=backend, **kw
                        )
                        self.assert_bitwise(got, want)

    def scalars(self, case):
        _, _, mass_weighted = case
        return dict(mass_weighted=mass_weighted)

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

        return inspect.unwrap(SparseIndexerLoss._logged_kl)


if __name__ == "__main__":
    unittest.main()
