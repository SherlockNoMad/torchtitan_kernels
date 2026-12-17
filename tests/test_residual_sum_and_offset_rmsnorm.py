# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.residual_sum_and_offset_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import residual_sum_and_offset_rmsnorm as op
from torchtitan_kernels.kernels.inductor_triton.residual_sum_and_offset_rmsnorm import (
    recipe,
    REGION,
)

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestResidualSumAndOffsetRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.residual_sum_and_offset_rmsnorm)
    NATIVE = staticmethod(op.native_residual_sum_and_offset_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_D

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(num_tokens=num_tokens, dim=dims["D"])
        kw = dict(device="cuda", dtype=torch.bfloat16)
        tangents = [torch.randn(num_tokens, dims["D"], **kw) for _ in range(2)]
        return primals, tangents

    def scalars(self, case):
        return {"eps": 1e-6}  # every Qwen3.5 ffn_norm

    def unsupported_inputs(self, backend):
        residual_TD, delta_TD, weight_D = self.make_inputs((64, {"D": 2048}))[0]
        return [
            [residual_TD.float(), delta_TD.float(), weight_D.float()],
            [residual_TD.t().contiguous().t(), delta_TD, weight_D],
            # Inductor compiles each symbolic size as >= 2.
            [residual_TD[:1], delta_TD[:1], weight_D],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors at 1M tokens. 2^31 elements or more
        # overflow the int32 specializations' indexing, a guard they check.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            x_TD = torch.empty(2**20, dims["D"], **kw)
            primals = [x_TD, x_TD, torch.empty(dims["D"], **kw)]
            expected = f"bf16_{dims['D']}" + (
                "_int64_indexing" if x_TD.numel() >= 2**31 else ""
            )
            with self.subTest(dims=dims):
                self.assertEqual(REGION.specialization(primals, eps=1e-6), expected)

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's reductions add in their own order. Outputs
        # and gradients agree to bf16 rounding, relative to each one's largest
        # entry (the input gradients near 0 cancel).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    op.residual_sum_and_offset_rmsnorm,
                    primals,
                    tangents,
                    backend="inductor_triton",
                    eps=1e-6,
                )
                want = forward_backward(
                    op.native_residual_sum_and_offset_rmsnorm,
                    primals,
                    tangents,
                    eps=1e-6,
                )
                for g, w in zip(got, want, strict=True):
                    atol = 2**-8 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=2**-6, atol=atol)

    def torchtitan_reference(self):
        from torchtitan.models.common.norm import residual_sum_and_norm
        from torchtitan.models.qwen3_5.model import OffsetRMSNorm

        reference_fn = inspect.unwrap(residual_sum_and_norm)
        norm_forward = inspect.unwrap(OffsetRMSNorm.forward)

        def reference(residual_TD, delta_TD, weight_D, *, eps):
            holder = torch.nn.Module()
            with torch.device("cuda"):
                holder.norm = OffsetRMSNorm.Config(
                    dim=residual_TD.shape[-1], eps=eps
                ).build()
            holder.norm.forward = types.MethodType(norm_forward, holder.norm)
            # functional_call runs the region with the test's weight in the norm.
            holder.forward = lambda residual, delta: reference_fn(
                residual, delta, holder.norm
            )
            return torch.func.functional_call(
                holder, {"norm.weight": weight_D}, (residual_TD, delta_TD)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
