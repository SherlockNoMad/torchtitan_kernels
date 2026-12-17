# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.qsa_block_kl``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import qsa_block_kl as op
from torchtitan_kernels.kernels.inductor_triton.qsa_block_kl import recipe, REGION

# Distinct dims (Flash Next and Qwen4 share their indexer).
DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())

# (num_tokens, dims): every model's dims at a few token counts, then the fewer
# blocks of a microbatch shorter than the token budget.
CASES = [(t, dims) for dims in DIMS for t in (256, 129, 2)] + [(300, {"B": 37})]


class TestQsaBlockKl(OpContract, unittest.TestCase):
    OP = staticmethod(op.qsa_block_kl)
    NATIVE = staticmethod(op.native_qsa_block_kl)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(num_tokens=num_tokens, num_selected=dims["B"])
        # The summed loss is divided by the step's token count.
        grad_loss = torch.rand((), device="cuda") / num_tokens
        return primals, [grad_loss]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss

        return inspect.unwrap(QSAIndexerLoss.block_kl)

    def unsupported_inputs(self, backend):
        scores_QB, teacher_QB = self.make_inputs((64, DIMS[0]))[0]
        return [
            [scores_QB.bfloat16(), teacher_QB.bfloat16()],
            [scores_QB.t().contiguous().t(), teacher_QB],  # column-major scores
            # Inductor compiles each symbolic size as >= 2.
            [scores_QB[:1], teacher_QB[:1]],
        ]

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's reductions add in their own order. The loss
        # and gradient agree to fp32 rounding, relative to each one's largest
        # entry (gradients near 0 cancel).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    op.qsa_block_kl, primals, tangents, backend="inductor_triton"
                )
                want = forward_backward(op.native_qsa_block_kl, primals, tangents)
                for g, w in zip(got, want, strict=True):
                    atol = 1e-5 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=1.3e-6, atol=atol)


if __name__ == "__main__":
    unittest.main()
