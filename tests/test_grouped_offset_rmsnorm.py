# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.grouped_offset_rmsnorm``."""

import inspect
import types
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import grouped_offset_rmsnorm as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestGroupedOffsetRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.grouped_offset_rmsnorm)
    NATIVE = staticmethod(op.native_grouped_offset_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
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

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (fp32, a
        # column-major x, a group size not a multiple of 4) run native,
        # through the triton backend too.
        native = op.native_grouped_offset_rmsnorm
        (x_TC, weight_C), (grad_TC,) = self.make_inputs(CASES[0])
        odd_group = (129, {"S": 4, "D": 1022})
        cases = [(case, self.make_inputs(case), False) for case in CASES[::3]] + [
            (CASES[0], ([x_TC.float(), weight_C.float()], [grad_TC.float()]), True),
            (CASES[0], ([x_TC.t().contiguous().t(), weight_C], [grad_TC]), True),
            (odd_group, self.make_inputs(odd_group), True),
        ]
        for i, (case, (primals, tangents), uses_native) in enumerate(cases):
            kw = self.scalars(case)
            with self.subTest(case=i), mock.patch.object(
                op, "native_grouped_offset_rmsnorm", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def scalars(self, case):
        # eps: every GroupedOffsetRMSNorm in torchtitan's flavors.
        return {"group_size": case[1]["D"], "eps": 1e-6}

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
