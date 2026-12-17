# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.situ_glu``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import situ_glu as op
from torchtitan_kernels.kernels.inductor_triton.situ_glu import REGION

# Every flavor's activation config.
BETA = 4.0
LINEAR_BETA = 25.0

# (num_tokens, dims, linear_beta): every model's dims at a few token counts,
# then torchtitan's unbounded up projection (no flavor uses it).
CASES = [
    (t, dims, LINEAR_BETA) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)
] + [(129, {"F": 3072}, None)]


class TestSituGlu(OpContract, unittest.TestCase):
    OP = staticmethod(op.situ_glu)
    NATIVE = staticmethod(op.native_situ_glu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, LINEAR_BETA)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, _ = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # Scaled so that both tanh bounds matter.
        gate_up_T2F = 8 * torch.randn(num_tokens, 2, dims["F"], **kw)
        tangent = torch.randn(num_tokens, dims["F"], **kw)
        return [gate_up_T2F.requires_grad_(True)], [tangent]

    def scalars(self, case):
        _, _, linear_beta = case
        return {"beta": BETA, "linear_beta": linear_beta}

    def unsupported_inputs(self, backend):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        return [
            [torch.randn(64, 2, 128, **kw).half()],
            [torch.randn(64, 128, 2, **kw).transpose(1, 2)],  # gate and up interleaved
            # Inductor compiles each symbolic size as >= 2.
            [torch.randn(1, 2, 128, **kw)],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens every model's output reaches
        # 2^31 elements, past the int32 specialization's guards.
        for dims in op.MODEL_DIMS.values():
            gate_up_T2F = torch.empty(2**20, 2, dims["F"], device="meta")
            with self.subTest(dims=dims):
                spec = REGION.specialization(
                    [gate_up_T2F.bfloat16()], beta=BETA, linear_beta=LINEAR_BETA
                )
                self.assertEqual(spec, "bf16_int64_indexing")

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import BinaryActivationFn, SiTUGLU

        call = inspect.unwrap(BinaryActivationFn.__call__)

        def reference(gate_up_T2F, *, beta, linear_beta):
            activation = SiTUGLU.Config(beta=beta, linear_beta=linear_beta).build()
            return call(activation, gate_up_T2F)

        return reference


if __name__ == "__main__":
    unittest.main()
