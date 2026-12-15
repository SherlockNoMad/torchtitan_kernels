# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_mix_activation``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import gated_residual_mix_activation as op
from torchtitan_kernels.kernels.inductor_triton.gated_residual_mix_activation import (
    recipe,
    REGION,
)

NUM_STREAMS = 4

# (num_tokens, rank): every model's dims at a few token counts, then shapes no
# model uses.
CASES = [
    (t, r)
    for r in dict.fromkeys(d["R"] for d in op.MODEL_DIMS.values())
    for t in (256, 129, 2)
] + [(129, 3), (2, 2)]


class TestGatedResidualMixActivation(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_mix_activation)
    NATIVE = staticmethod(op.native_gated_residual_mix_activation)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0, num_streams=NUM_STREAMS):
        num_tokens, rank = case
        torch.manual_seed(seed)
        (down_TR,) = recipe.make_primals(
            num_tokens=num_tokens,
            rank=rank,
            num_streams=num_streams,
            dtype=torch.bfloat16,
        )
        tangent = torch.randn(num_tokens, rank, device="cuda", dtype=torch.bfloat16)
        return [down_TR, num_streams], [tangent]

    def region_inputs(self, primals):
        down_TR, num_streams = primals
        return [down_TR], {"num_streams": num_streams}

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.mix_activation)

    def unsupported_inputs(self, backend):
        (down_TR, num_streams), _ = self.make_inputs((64, 32))
        return [
            [down_TR.detach().half(), num_streams],  # no fp16 specialization
            [down_TR.t().contiguous().t(), num_streams],  # column-major
            self.make_inputs((64, 32), num_streams=3)[0],  # not compiled in
            self.make_inputs((1, 32))[0],  # T < 2
        ]


if __name__ == "__main__":
    unittest.main()
