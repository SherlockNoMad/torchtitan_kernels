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

from contract import OpContract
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
        residual_TD = torch.randn(num_tokens, dims["D"], **kw).requires_grad_(True)
        delta_TD = torch.randn(num_tokens, dims["D"], **kw).requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_D = (0.1 * torch.randn(dims["D"], **kw)).requires_grad_(True)
        tangents = [torch.randn(num_tokens, dims["D"], **kw) for _ in range(2)]
        return [residual_TD, delta_TD, weight_D], tangents

    def scalars(self, case):
        return {"eps": 1e-6}  # every Qwen3.5 ffn_norm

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
