# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_hc_split_sinkhorn``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import deepseek_v4_hc_split_sinkhorn as op

KERNEL = "torchtitan_kernels.interfaces.deepseek_v4_hc_split_sinkhorn.deepseek_v4_hc_split_sinkhorn"

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [
    (t, dims)
    for dims in {repr(d): d for d in op.MODEL_DIMS.values()}.values()
    for t in (256, 129, 2)
]


class TestDeepSeekV4HcSplitSinkhorn(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_hc_split_sinkhorn)
    NATIVE = staticmethod(op.native_deepseek_v4_hc_split_sinkhorn)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    # hc_scale and hc_base are parameters: their gradients sum over tokens.
    NON_TOKEN_PRIMALS = (1, 2)

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        m = dims["M"]
        c = (2 + m) * m
        torch.manual_seed(seed)
        # HcPre's mixes: an fp32 linear of the RMS-normalized branches.
        mixes_TC = torch.randn(num_tokens, c, device="cuda")
        hc_scale_3 = 0.5 + torch.rand(3, device="cuda")
        hc_base_C = 0.5 * torch.randn(c, device="cuda")
        primals = [t.requires_grad_(True) for t in (mixes_TC, hc_scale_3, hc_base_C)]
        tangents = [
            torch.randn(num_tokens, m, device="cuda"),
            torch.randn(num_tokens, m, device="cuda"),
            torch.randn(num_tokens, m, m, device="cuda"),
        ]
        return primals, tangents

    def scalars(self, case):
        return {
            "hc_mult": case[1]["M"],
            "sinkhorn_iters": op.SINKHORN_ITERS,
            "eps": op.EPS,
        }

    def unsupported_inputs(self, backend):
        mixes_TC, hc_scale_3, hc_base_C = self.make_inputs(CASES[0])[0]
        return [
            [mixes_TC.double(), hc_scale_3, hc_base_C],
            [mixes_TC, hc_scale_3.bfloat16(), hc_base_C],
            [mixes_TC.t().contiguous().t(), hc_scale_3, hc_base_C],
            [mixes_TC.cpu(), hc_scale_3.cpu(), hc_base_C.cpu()],
        ]

    def test_triton_bitwise_with_strided_tangents(self):
        # Native's sums follow the tangents' layout; the backward runs
        # native's ops when a tangent isn't contiguous.
        for t in (16, 300):
            case = (t, {"M": 4})
            primals, (pre, post, comb) = self.make_inputs(case)
            layouts = {
                "comb transposed": [pre, post, torch.randn_like(comb).transpose(1, 2)],
                "pre and post T last": [
                    torch.randn(4, t, device="cuda").t(),
                    torch.randn(4, t, device="cuda").t(),
                    comb,
                ],
                "comb T last": [
                    pre,
                    post,
                    torch.randn(4, 4, t, device="cuda").permute(2, 0, 1),
                ],
                "expanded": [pre[:1].expand(t, 4), post, comb[:1].expand(t, 4, 4)],
            }
            for name, tangents in layouts.items():
                with self.subTest(t=t, layout=name):
                    kw = self.scalars(case)
                    self.assert_bitwise(
                        forward_backward(
                            self.OP, primals, tangents, backend="triton", **kw
                        ),
                        forward_backward(self.NATIVE, primals, tangents, **kw),
                    )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _hc_split_sinkhorn runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.mhc import _hc_split_sinkhorn

        primals, tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        triton = op._triton_deepseek_v4_hc_split_sinkhorn
        with mock.patch.object(
            op, "_triton_deepseek_v4_hc_split_sinkhorn", wraps=triton
        ) as spy:
            with override_kernels({"deepseek_v4_hc_split_sinkhorn": KERNEL}):
                got = forward_backward(_hc_split_sinkhorn, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                inspect.unwrap(_hc_split_sinkhorn), primals, tangents, **kw
            ),
        )

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4 import mhc

        if not hasattr(mhc, "_hc_split_sinkhorn"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(mhc._hc_split_sinkhorn)


if __name__ == "__main__":
    unittest.main()
