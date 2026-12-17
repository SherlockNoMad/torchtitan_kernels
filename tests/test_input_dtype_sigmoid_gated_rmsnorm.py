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

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import input_dtype_sigmoid_gated_rmsnorm as op
from torchtitan_kernels.kernels.inductor_triton.input_dtype_sigmoid_gated_rmsnorm import (
    recipe,
    REGION,
)

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestInputDtypeSigmoidGatedRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.input_dtype_sigmoid_gated_rmsnorm)
    NATIVE = staticmethod(op.native_input_dtype_sigmoid_gated_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel needs it to stay close to native; default torch.compile doesn't compute as native does.
    COMPILE_OPTIONS = {"strict_pointwise": True}
    NON_TOKEN_PRIMALS = (2,)  # weight_V

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens, num_heads=dims["H"], head_dim=dims["V"]
        )
        tangent = torch.randn(primals[0].shape, device="cuda", dtype=torch.bfloat16)
        return primals, [tangent]

    def scalars(self, case):
        return {
            "eps": 1e-6
        }  # GatedDeltaNet's norm in every Flash Next and Qwen4 flavor

    def unsupported_inputs(self, backend):
        x_THV, gate_THV, weight_V = self.make_inputs((64, {"H": 4, "V": 128}))[0]
        return [
            [x_THV.float(), gate_THV.float(), weight_V.float()],
            [x_THV.transpose(0, 1), gate_THV.transpose(0, 1), weight_V],
            # Inductor compiles each symbolic size as >= 2.
            [x_THV[:1], gate_THV[:1], weight_V],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors at 1M tokens, 2^31 elements or more, which
        # overflow the int32 specialization's indexing (a guard it checks).
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            x_THV = torch.empty(2**20, dims["H"], dims["V"], **kw)
            primals = [x_THV, x_THV, torch.empty(dims["V"], **kw)]
            self.assertEqual(
                REGION.specialization(primals, eps=1e-6), "bf16_128_int64_indexing"
            )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's reductions add in their own order. Outputs
        # and gradients agree to bf16 rounding of those sums.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                torch.testing.assert_close(
                    forward_backward(
                        op.input_dtype_sigmoid_gated_rmsnorm,
                        primals,
                        tangents,
                        backend="inductor_triton",
                        eps=1e-6,
                    ),
                    forward_backward(
                        op.native_input_dtype_sigmoid_gated_rmsnorm,
                        primals,
                        tangents,
                        eps=1e-6,
                    ),
                )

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
