# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_write_gates``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import gated_residual_write_gates as op
from torchtitan_kernels.kernels.inductor_triton.gated_residual_write_gates import (
    recipe,
    REGION,
)

# (num_tokens, num_streams): every model's dims at a few token counts.
CASES = [
    (t, s)
    for s in dict.fromkeys(d["S"] for d in op.MODEL_DIMS.values())
    for t in (256, 129, 2)
]


class TestGatedResidualWriteGates(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_write_gates)
    NATIVE = staticmethod(op.native_gated_residual_write_gates)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, num_streams = case
        torch.manual_seed(seed)
        (inject_TS,) = recipe.make_primals(
            num_tokens=num_tokens, num_streams=num_streams, dtype=torch.bfloat16
        )
        tangent = torch.randn(
            num_tokens, num_streams, device="cuda", dtype=torch.bfloat16
        )
        return [inject_TS, num_streams], [tangent]

    def region_inputs(self, primals):
        inject_TS, num_streams = primals
        return [inject_TS], {"num_streams": num_streams}

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.write_gates)

    def unsupported_inputs(self, backend):
        (inject_TS, num_streams), _ = self.make_inputs((64, 4))
        return [
            [inject_TS.detach().half(), num_streams],  # no fp16 specialization
            [inject_TS.t().contiguous().t(), num_streams],  # column-major
            self.make_inputs((64, 2))[0],  # not compiled in
            self.make_inputs((1, 4))[0],  # T < 2
        ]


if __name__ == "__main__":
    unittest.main()
