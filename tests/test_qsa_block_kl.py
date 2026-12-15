# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.qsa_block_kl``."""

import inspect
import unittest

import torch

from contract import OpContract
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

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss

        return inspect.unwrap(QSAIndexerLoss.block_kl)


if __name__ == "__main__":
    unittest.main()
