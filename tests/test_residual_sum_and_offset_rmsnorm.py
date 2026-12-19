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

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestResidualSumAndOffsetRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.residual_sum_and_offset_rmsnorm)
    NATIVE = staticmethod(op.native_residual_sum_and_offset_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_D

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        residual_TD = torch.randn(num_tokens, dims["D"], **kw)
        delta_TD = torch.randn(num_tokens, dims["D"], **kw)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_D = 0.1 * torch.randn(dims["D"], **kw)
        primals = [t.requires_grad_(True) for t in (residual_TD, delta_TD, weight_D)]
        tangents = [torch.randn(num_tokens, dims["D"], **kw) for _ in range(2)]
        return primals, tangents

    def scalars(self, case):
        return {"eps": 1e-6}  # every Qwen3.5 ffn_norm

    def unsupported_inputs(self, backend):
        residual_TD, delta_TD, weight_D = self.make_inputs((64, {"D": 2048}))[0]
        # fp32, column-major, fewer than 16 tokens (where ATen sums a row in
        # another order), and D % 4 != 0.
        return [
            [residual_TD.float(), delta_TD.float(), weight_D.float()],
            [residual_TD.t().contiguous().t(), delta_TD, weight_D],
            self.make_inputs((15, CASES[0][1]))[0],
            self.make_inputs((129, {"D": 2050}))[0],
        ]

    def test_triton_edge_inputs(self):
        # The fewest tokens the kernels take (16).
        primals, tangents = self.make_inputs((16, CASES[0][1]))
        kw = self.scalars(CASES[0])
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(
                op.native_residual_sum_and_offset_rmsnorm, primals, tangents, **kw
            ),
        )

    def test_triton_two_pass_backward(self):
        # Just past the token count where ATen's weight-gradient sum splits
        # over CTAs, its accumulators have few rows each, and the backward
        # takes its two-pass path with several CTAs (the 256- and 129-token
        # cases take it with one CTA, the 4096-token cases the one-pass path).
        for dim in (1024, 8192):
            with self.subTest(dim=dim):
                primals, tangents = self.make_inputs((1025, {"D": dim}))
                kw = self.scalars(CASES[0])
                self.assert_bitwise(
                    forward_backward(
                        self._op, primals, tangents, backend="triton", **kw
                    ),
                    forward_backward(
                        op.native_residual_sum_and_offset_rmsnorm,
                        primals,
                        tangents,
                        **kw,
                    ),
                )

    def test_triton_keeps_denormals(self):
        # With eps = 0, a row of h below about 1e-19 has a denormal
        # mean(h^2) + eps, whose rsqrt native keeps finite; libdevice must not
        # flush it to zero.
        primals, tangents = self.make_inputs((256, {"D": 2048}))
        with torch.no_grad():
            primals[0].mul_(1e-20)
            primals[1].mul_(1e-20)
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", eps=0.0),
            forward_backward(
                op.native_residual_sum_and_offset_rmsnorm, primals, tangents, eps=0.0
            ),
        )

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
