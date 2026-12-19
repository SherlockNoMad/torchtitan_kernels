# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_hc_pre_reduce``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import deepseek_v4_hc_pre_reduce as op

KERNEL = (
    "torchtitan_kernels.interfaces.deepseek_v4_hc_pre_reduce.deepseek_v4_hc_pre_reduce"
)

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestDeepSeekV4HcPreReduce(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_hc_pre_reduce)
    NATIVE = staticmethod(op.native_deepseek_v4_hc_pre_reduce)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        m, d = dims["M"], dims["D"]
        torch.manual_seed(seed)
        # HcPre casts the bf16 branches to float32 (a [T, M * D] tensor viewed
        # as [T, M, D]); pre = sigmoid(.) + eps from HcSplitSinkhorn.
        x_TMD = (
            torch.randn(num_tokens, m * d, device="cuda", dtype=torch.bfloat16)
            .float()
            .view(num_tokens, m, d)
        )
        pre_TM = torch.randn(num_tokens, m, device="cuda").sigmoid() + 1e-6
        primals = [x_TMD.requires_grad_(True), pre_TM.requires_grad_(True)]
        tangent_TD = torch.randn(num_tokens, d, device="cuda", dtype=torch.bfloat16)
        return primals, [tangent_TD]

    def scalars(self, case):
        return {"out_dtype": torch.bfloat16}

    def unsupported_inputs(self, backend):
        x_TMD, pre_TM = self.make_inputs(CASES[0])[0]
        return [
            [x_TMD.bfloat16(), pre_TM],
            [x_TMD, pre_TM.bfloat16()],
            [x_TMD.transpose(0, 1).contiguous().transpose(0, 1), pre_TM],
            [x_TMD.cpu(), pre_TM.cpu()],
            # a D whose sum over D splits rows across warps
            [x_TMD.new_zeros(x_TMD.shape[:-1] + (8192,)), pre_TM],
        ]

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _hc_pre_reduce runs the default backend (triton) inside
        # override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.mhc import _hc_pre_reduce

        primals, tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        triton = op._triton_deepseek_v4_hc_pre_reduce
        with mock.patch.object(
            op, "_triton_deepseek_v4_hc_pre_reduce", wraps=triton
        ) as spy:
            with override_kernels({"deepseek_v4_hc_pre_reduce": KERNEL}):
                got = forward_backward(_hc_pre_reduce, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(inspect.unwrap(_hc_pre_reduce), primals, tangents, **kw),
        )

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4 import mhc

        if not hasattr(mhc, "_hc_pre_reduce"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(mhc._hc_pre_reduce)


if __name__ == "__main__":
    unittest.main()
