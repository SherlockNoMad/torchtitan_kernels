# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.input_dtype_sigmoid_gated_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import input_dtype_sigmoid_gated_rmsnorm as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestInputDtypeSigmoidGatedRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.input_dtype_sigmoid_gated_rmsnorm)
    NATIVE = staticmethod(op.native_input_dtype_sigmoid_gated_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_V

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        shape = (num_tokens, dims["H"], dims["V"])
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        x_THV = torch.randn(shape, **kw).requires_grad_(True)
        gate_THV = torch.randn(shape, **kw).requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_V = (1.0 + 0.1 * torch.randn(dims["V"], **kw)).requires_grad_(True)
        return [x_THV, gate_THV, weight_V], [torch.randn(shape, **kw)]

    def scalars(self, case):
        return {
            "eps": 1e-6
        }  # GatedDeltaNet's norm in every Flash Next and Qwen4 flavor

    def unsupported_inputs(self, backend):
        # fp32 x and gate, V != 128, an fp32 weight, x [H, T, V] in memory: the
        # triton kernels don't take them.
        (x_THV, gate_THV, weight_V), _ = self.make_inputs(CASES[0])
        return [
            [x_THV.float(), gate_THV.float(), weight_V],
            [x_THV[..., :64], gate_THV[..., :64], weight_V[:64]],
            [x_THV, gate_THV, weight_V.float()],
            [x_THV.transpose(0, 1).contiguous().transpose(0, 1), gate_THV, weight_V],
        ]

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import Sigmoid
        from torchtitan.models.qwen3_8_flash_next.norm import InputDtypeGatedRMSNorm

        forward = inspect.unwrap(InputDtypeGatedRMSNorm.forward)

        def reference(x_THV, gate_THV, weight_V, *, eps):
            with torch.device("cuda"):
                norm = InputDtypeGatedRMSNorm.Config(
                    dim=x_THV.shape[-1], eps=eps, activation_fn=Sigmoid.Config()
                ).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(
                norm, {"weight": weight_V}, (x_THV, gate_THV)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
