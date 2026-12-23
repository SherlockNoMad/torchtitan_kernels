# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.qsa_block_kl``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from ticket_graphs import (
    check_new_pool_ordered_across_streams,
    check_tickets_in_cuda_graphs,
)
from torchtitan_kernels.interfaces import qsa_block_kl as op

# Distinct dims (Flash Next and Qwen4 share their indexer).
DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in DIMS for t in (256, 129, 2)]


class TestQsaBlockKl(OpContract, unittest.TestCase):
    OP = staticmethod(op.qsa_block_kl)
    NATIVE = staticmethod(op.native_qsa_block_kl)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        num_selected = dims["B"]
        torch.manual_seed(seed)
        # Used slots first; the last token is padding and selects none.
        num_used_Q = torch.randint(num_selected + 1, (num_tokens,), device="cuda")
        num_used_Q[0], num_used_Q[-1] = num_selected, 0
        used_QB = torch.arange(num_selected, device="cuda") < num_used_Q[:, None]
        # Head-summed ReLU scores: non-negative, -inf in unused slots.
        scores_QB = (
            torch.randn(num_tokens, num_selected, device="cuda")
            .abs_()
            .mul_(4)
            .masked_fill_(~used_QB, -torch.inf)
            .requires_grad_(True)
        )
        # Max-pooled head-mean attention probabilities: 0 in unused slots, and
        # some blocks get none of the attention.
        teacher_QB = torch.rand(num_tokens, num_selected, device="cuda") * used_QB
        teacher_QB[torch.rand_like(teacher_QB) < 1 / 16] = 0.0
        teacher_QB /= num_selected
        # The summed loss is divided by the step's token count.
        grad_loss = torch.rand((), device="cuda") / num_tokens
        return [scores_QB, teacher_QB], [grad_loss]

    def test_forward_in_cuda_graphs(self):
        # The fused forward's counters (kernels._semaphores, a TicketPool) in
        # CUDA graphs, on several streams, and a new pool's first calls on two
        # streams (tests/ticket_graphs.py).
        from torchtitan_kernels.kernels.triton.qsa_block_kl import kernels

        for case in [(256, DIMS[0]), (4096, DIMS[0])]:
            sets = []
            for seed in range(3):
                primals, _ = self.make_inputs(case, seed=seed)
                sets.append([x.detach() for x in primals])
            with self.subTest(case=case[0]), torch.no_grad():
                wants = [[op.native_qsa_block_kl(*x)] for x in sets]
            with self.subTest(case=case[0]):
                check_tickets_in_cuda_graphs(
                    self,
                    kernels,
                    "_semaphores",
                    lambda x: [self._op(*x, backend="triton")],
                    sets,
                    wants,
                )
                check_new_pool_ordered_across_streams(
                    self,
                    kernels,
                    "_semaphores",
                    lambda x: [self._op(*x, backend="triton")],
                    sets,
                    wants,
                )

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (a
        # microbatch's smaller B) run native, through the triton backend too.
        native = op.native_qsa_block_kl
        for case, uses_native in [
            (CASES[0], False),
            # The fewest slots whose sum takes more than 1024 CTAs (1025): the
            # last CTA's threads each add three CTAs' sums.
            ((262160, {"B": 512}), False),
            ((129, {"B": 384}), True),
            ((129, {"B": 100}), True),
        ]:
            primals, tangents = self.make_inputs(case)
            with self.subTest(case=case), mock.patch.object(
                op, "native_qsa_block_kl", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_nonfinite_rows(self):
        # Rows with +inf or NaN scores (one each, then both with a -inf
        # slot) and a row of all -inf: every bitwise backend matches native
        # byte for byte, NaN payloads included; the loss is NaN.
        inf, nan = float("inf"), float("nan")
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        for dims in DIMS:
            primals, tangents = self.make_inputs((256, dims))
            scores_QB = primals[0]
            with torch.no_grad():
                scores_QB[3, 5] = inf
                scores_QB[4, 7] = nan
                scores_QB[5, 8:11] = torch.tensor([inf, -inf, nan])
                scores_QB[6] = -inf
            want = forward_backward(type(self).NATIVE, primals, tangents)
            for backend in backends:
                with self.subTest(dims=dims, backend=backend):
                    got = forward_backward(self._op, primals, tangents, backend=backend)
                    self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss

        return inspect.unwrap(QSAIndexerLoss.block_kl)


if __name__ == "__main__":
    unittest.main()
