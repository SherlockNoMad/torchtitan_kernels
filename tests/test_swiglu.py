# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.swiglu``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import swiglu as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestSwiglu(OpContract, unittest.TestCase):
    OP = staticmethod(op.swiglu)
    NATIVE = staticmethod(op.native_swiglu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        gate_up_T2F = torch.randn(num_tokens, 2, dims["F"], **kw).requires_grad_(True)
        return [gate_up_T2F], [torch.randn(num_tokens, dims["F"], **kw)]

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import BinaryActivationFn, SwiGLU

        activation = SwiGLU.Config().build()
        call = inspect.unwrap(BinaryActivationFn.__call__)
        return lambda gate_up_T2F: call(activation, gate_up_T2F)


if __name__ == "__main__":
    unittest.main()
