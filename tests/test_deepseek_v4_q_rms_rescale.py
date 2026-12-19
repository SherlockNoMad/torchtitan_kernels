# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_q_rms_rescale``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import deepseek_v4_q_rms_rescale as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]

# DeepSeek-V4's norm_eps.
EPS = 1e-6


class TestDeepSeekV4QRmsRescale(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_q_rms_rescale)
    NATIVE = staticmethod(op.native_deepseek_v4_q_rms_rescale)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        # wq_b's output: bf16, contiguous [T, H, D].
        q_THD = torch.randn(
            num_tokens, dims["H"], dims["D"], device="cuda", dtype=torch.bfloat16
        )
        q_THD.requires_grad_(True)
        tangent_THD = torch.randn_like(q_THD)
        return [q_THD], [tangent_THD]

    def scalars(self, case):
        return {"eps": EPS}

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4 import attention

        # torchtitan before the override point (SherlockNoMad/torchtitan#14)
        # inlines the same expression in DeepSeekV4Attention.forward.
        reference = getattr(attention, "_q_rms_rescale", None)
        return None if reference is None else inspect.unwrap(reference)


if __name__ == "__main__":
    unittest.main()
