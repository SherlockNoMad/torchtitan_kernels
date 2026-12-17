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
from torchtitan_kernels.kernels.inductor_triton.gated_residual_write_gates import REGION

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
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims["S"])

    def make_inputs(self, case, seed=0):
        num_tokens, num_streams = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        inject_TS = torch.randn(num_tokens, num_streams, **kw).requires_grad_(True)
        tangent = torch.randn(num_tokens, num_streams, **kw)
        return [inject_TS, num_streams], [tangent]

    def unsupported_inputs(self, backend):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        return [
            [torch.randn(64, 4, **kw).half(), 4],
            [torch.randn(4, 64, **kw).t(), 4],  # stream-major
            [torch.randn(64, 4, **kw), 2],  # another num_streams
        ]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.write_gates)


if __name__ == "__main__":
    unittest.main()
