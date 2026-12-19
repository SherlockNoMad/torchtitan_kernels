# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.silu_gated_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import silu_gated_rmsnorm as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestSiluGatedRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.silu_gated_rmsnorm)
    NATIVE = staticmethod(op.native_silu_gated_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_V

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        shape = (num_tokens, dims["H"], dims["V"])
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # The packed GDN kernel returns token-minor storage.
        x_THV = (
            torch.randn(dims["H"], dims["V"], num_tokens, **kw)
            .permute(2, 0, 1)
            .requires_grad_(True)
        )
        gate_THV = torch.randn(shape, **kw).requires_grad_(True)
        # preserve_dtype_params keeps the weight in fp32 under FSDP mixed precision.
        weight_V = 1.0 + 0.1 * torch.randn(dims["V"], device="cuda")
        weight_V.requires_grad_(True)
        return [x_THV, gate_THV, weight_V], [torch.randn(shape, **kw)]

    def scalars(self, case):
        return {"eps": 1e-6}  # GatedDeltaNet's norm in every Qwen3.5 flavor

    def unsupported_inputs(self, backend):
        # fp32 x and gate, V != 128, an fp16 weight, x [T, V, H] in memory: the
        # triton kernels don't take them.
        (x_THV, gate_THV, weight_V), _ = self.make_inputs(CASES[0])
        return [
            [x_THV.float(), gate_THV.float(), weight_V],
            [x_THV[..., :64], gate_THV[..., :64], weight_V[:64]],
            [x_THV, gate_THV, weight_V.half()],
            [x_THV.permute(0, 2, 1).contiguous().permute(0, 2, 1), gate_THV, weight_V],
        ]

    def test_triton_edge_inputs(self):
        # A contiguous x (the CASES' x is token-minor).
        (x_THV, gate_THV, weight_V), tangents = self.make_inputs(CASES[0])
        primals = [x_THV.contiguous(), gate_THV, weight_V]
        kw = self.scalars(CASES[0])
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(op.native_silu_gated_rmsnorm, primals, tangents, **kw),
        )

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import SiLU
        from torchtitan.models.common.norm import GatedRMSNorm

        forward = inspect.unwrap(GatedRMSNorm.forward)

        def reference(x_THV, gate_THV, weight_V, *, eps):
            with torch.device("cuda"):
                norm = GatedRMSNorm.Config(
                    dim=x_THV.shape[-1], eps=eps, activation_fn=SiLU.Config()
                ).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(
                norm, {"weight": weight_V}, (x_THV, gate_THV)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
