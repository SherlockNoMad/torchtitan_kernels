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
    CASES = CASES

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

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import BinaryActivationFn, SiTUGLU

        call = inspect.unwrap(BinaryActivationFn.__call__)

        def reference(gate_up_T2F, *, beta, linear_beta):
            activation = SiTUGLU.Config(beta=beta, linear_beta=linear_beta).build()
            return call(activation, gate_up_T2F)

        return reference


if __name__ == "__main__":
    unittest.main()
