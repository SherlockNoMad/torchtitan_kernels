# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.grouped_offset_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import grouped_offset_rmsnorm as op
from torchtitan_kernels.kernels.inductor_triton.grouped_offset_rmsnorm import REGION

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestGroupedOffsetRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.grouped_offset_rmsnorm)
    NATIVE = staticmethod(op.native_grouped_offset_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_C

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        num_channels = dims["S"] * dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        x_TC = torch.randn(num_tokens, num_channels, **kw)
        # Scale each stream differently: one RMS over all C channels would be wrong.
        x_TC = x_TC * torch.arange(1, dims["S"] + 1, **kw).repeat_interleave(dims["D"])
        x_TC.requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_C = (0.1 * torch.randn(num_channels, **kw)).requires_grad_(True)
        return [x_TC, weight_C], [torch.randn(x_TC.shape, **kw)]

    def scalars(self, case):
        # eps: every GroupedOffsetRMSNorm in torchtitan's flavors.
        return {"group_size": case[1]["D"], "eps": 1e-6}

    def unsupported_inputs(self, backend):
        x_TC, weight_C = self.make_inputs(CASES[0])[0]
        return [
            [x_TC.float(), weight_C.float()],
            [x_TC[:, :5120], weight_C[:5120]],  # two streams: no model's C
            [x_TC.t().contiguous().t(), weight_C],  # column-major
            # Inductor compiles each symbolic size as >= 2.
            [x_TC[:1], weight_C],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Past 2^31 / C tokens the [T, C] tensors
        # span 2^31 elements, past the int32 guards.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            channels = dims["S"] * dims["D"]
            primals = [
                torch.empty(2**31 // channels + 1, channels, **kw),
                torch.empty(channels, **kw),
            ]
            with self.subTest(dims=dims):
                spec = REGION.specialization(primals, **self.scalars((0, dims)))
                self.assertEqual(spec, f"bf16_{dims['S']}x{dims['D']}_int64_indexing")

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's sums (each group's mean over D, the weight
        # gradient over rows) add in their own order. Each result agrees to a
        # bf16 ulp, or to fp32 rounding relative to its largest entry.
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
        from torchtitan.models.qwen3_8_flash_next.norm import GroupedOffsetRMSNorm

        forward = inspect.unwrap(GroupedOffsetRMSNorm.forward)

        def reference(x_TC, weight_C, *, group_size, eps):
            with torch.device("cuda"):
                norm = GroupedOffsetRMSNorm.Config(
                    dim=x_TC.shape[-1], group_size=group_size, eps=eps
                ).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(norm, {"weight": weight_C}, (x_TC,))

        return reference


if __name__ == "__main__":
    unittest.main()
