# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_hc_post``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import deepseek_v4_hc_post as op

KERNEL = "torchtitan_kernels.interfaces.deepseek_v4_hc_post.deepseek_v4_hc_post"

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestDeepSeekV4HcPost(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_hc_post)
    NATIVE = staticmethod(op.native_deepseek_v4_hc_post)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        m, d = dims["M"], dims["D"]
        torch.manual_seed(seed)
        bf16 = dict(device="cuda", dtype=torch.bfloat16)
        f32 = dict(device="cuda", dtype=torch.float32)
        x_TD = torch.randn(num_tokens, d, **bf16)
        residual_TMD = torch.randn(num_tokens, m, d, **bf16)
        # As HcSplitSinkhorn makes them: post = 2 * sigmoid(.) in (0, 2), and
        # comb positive with rows and columns summing to about 1.
        post_TM = 2 * torch.randn(num_tokens, m, **f32).sigmoid()
        comb_TMM = torch.randn(num_tokens, m, m, **f32).softmax(-1)
        comb_TMM = comb_TMM / comb_TMM.sum(-2, keepdim=True)
        primals = [
            t.requires_grad_(True) for t in (x_TD, residual_TMD, post_TM, comb_TMM)
        ]
        tangent_TMD = torch.randn(num_tokens, m, d, **bf16)
        return primals, [tangent_TMD]

    def unsupported_inputs(self, backend):
        x_TD, residual_TMD, post_TM, comb_TMM = self.make_inputs(CASES[0])[0]
        t = x_TD.shape[0]
        strided_residual = residual_TMD.transpose(0, 1).contiguous().transpose(0, 1)
        return [
            [x_TD.float(), residual_TMD.float(), post_TM, comb_TMM],
            [x_TD, residual_TMD, post_TM.bfloat16(), comb_TMM],
            [x_TD, strided_residual, post_TM, comb_TMM],
            [x_TD.cpu(), residual_TMD.cpu(), post_TM.cpu(), comb_TMM.cpu()],
            # a D whose sums over D split rows across warps
            [x_TD.new_zeros(t, 8192), x_TD.new_zeros(t, 4, 8192), post_TM, comb_TMM],
        ]

    def test_triton_bitwise_with_strided_tangents(self):
        # Native's sums follow the tangent's layout; the backward runs
        # native's ops for a tangent that isn't contiguous.
        for t, d in [(16, 512), (300, 4096)]:
            primals, _ = self.make_inputs((t, {"M": 4, "D": d}))
            bf16 = dict(device="cuda", dtype=torch.bfloat16)
            layouts = {
                "D and M swapped": torch.randn(t, d, 4, **bf16).transpose(1, 2),
                "T last": torch.randn(4, d, t, **bf16).permute(2, 0, 1),
                "T and M swapped": torch.randn(4, t, d, **bf16).transpose(0, 1),
                "expanded": torch.randn(1, 4, d, **bf16).expand(t, 4, d),
            }
            for name, tangent_TMD in layouts.items():
                with self.subTest(t=t, d=d, layout=name):
                    self.assert_bitwise(
                        forward_backward(
                            self.OP, primals, [tangent_TMD], backend="triton"
                        ),
                        forward_backward(self.NATIVE, primals, [tangent_TMD]),
                    )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _hc_post runs the default backend (triton) inside
        # override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.mhc import _hc_post

        primals, tangents = self.make_inputs(CASES[0])
        triton = op._triton_deepseek_v4_hc_post
        with mock.patch.object(op, "_triton_deepseek_v4_hc_post", wraps=triton) as spy:
            with override_kernels({"deepseek_v4_hc_post": KERNEL}):
                got = forward_backward(_hc_post, primals, tangents)
        spy.assert_called_once()
        self.assert_bitwise(
            got, forward_backward(inspect.unwrap(_hc_post), primals, tangents)
        )

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4 import mhc

        if not hasattr(mhc, "_hc_post"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(mhc._hc_post)


if __name__ == "__main__":
    unittest.main()
