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
from torchtitan_kernels.kernels.inductor_triton.silu_gated_rmsnorm import REGION

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestSiluGatedRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.silu_gated_rmsnorm)
    NATIVE = staticmethod(op.native_silu_gated_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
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

    def slice_tokens(self, tensors, k):
        # A k-token batch's x is token-minor too, which a dense copy loses.
        def sliced(t):
            if not isinstance(t, torch.Tensor):
                return t
            if t.dim() == 3 and t.stride(0) == 1:  # token-minor [H, V, T] storage
                out = t.new_empty(t.shape[1], t.shape[2], k).permute(2, 0, 1)
                return out.copy_(t[:k])
            return t[:k].clone(memory_format=torch.preserve_format)

        return [sliced(t) for t in tensors]

    def unsupported_inputs(self, backend):
        x_THV, gate_THV, weight_V = self.make_inputs(CASES[0])[0]
        return [
            [x_THV.contiguous(), gate_THV, weight_V],  # token-major x
            [x_THV, gate_THV, weight_V.bfloat16()],
            # Inductor compiles each symbolic size as >= 2.
            [x_THV[:1], gate_THV[:1], weight_V],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Past 2^31 / (128 H) tokens the [T, H, V]
        # tensors span 2^31 elements, past the int32 guards.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            num_tokens = 2**31 // (dims["H"] * dims["V"]) + 1
            x_THV = torch.empty(dims["H"], dims["V"], num_tokens, **kw).permute(2, 0, 1)
            gate_THV = torch.empty(num_tokens, dims["H"], dims["V"], **kw)
            weight_V = torch.empty(dims["V"], device="meta")
            with self.subTest(dims=dims):
                spec = REGION.specialization([x_THV, gate_THV, weight_V], eps=1e-6)
                self.assertEqual(spec, "bf16_token_minor_x_128_int64_indexing")

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's sums (each row's mean over V, the weight
        # gradient over rows) add in their own order. Each result agrees to a
        # bf16 ulp (the weight gradient, fp32, to fp32 rounding of its sum).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got = forward_backward(
                    self._op, primals, tangents, backend="inductor_triton", **kw
                )
                want = forward_backward(self.NATIVE, primals, tangents, **kw)
                for g, w in zip(got, want, strict=True):
                    atol = 1e-5 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=2**-7, atol=atol)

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
