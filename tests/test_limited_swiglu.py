# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.limited_swiglu``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import limited_swiglu as op

# DeepSeek-V4's swiglu_limit.
LIMIT = 10.0

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestLimitedSwiglu(OpContract, unittest.TestCase):
    OP = staticmethod(op.limited_swiglu)
    NATIVE = staticmethod(op.native_limited_swiglu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # Scaled so that a few percent of the values are clamped.
        gate_up_T2F = 5 * torch.randn(num_tokens, 2, dims["F"], **kw)
        tangent = torch.randn(num_tokens, dims["F"], **kw)
        return [gate_up_T2F.requires_grad_(True)], [tangent]

    def scalars(self, case):
        return {"limit": LIMIT}

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import (
            BinaryActivationFn,
            LimitedSwiGLU,
        )

        call = inspect.unwrap(BinaryActivationFn.__call__)

        def reference(gate_up_T2F, *, limit):
            return call(LimitedSwiGLU.Config(limit=limit).build(), gate_up_T2F)

        return reference


if __name__ == "__main__":
    unittest.main()
