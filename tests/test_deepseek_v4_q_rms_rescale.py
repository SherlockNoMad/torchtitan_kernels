# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_q_rms_rescale``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import deepseek_v4_q_rms_rescale as op

KERNEL = (
    "torchtitan_kernels.interfaces.deepseek_v4_q_rms_rescale.deepseek_v4_q_rms_rescale"
)

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]

# DeepSeek-V4's norm_eps.
EPS = 1e-6


class TestDeepSeekV4QRmsRescale(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_q_rms_rescale)
    NATIVE = staticmethod(op.native_deepseek_v4_q_rms_rescale)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        # wq_b's output: bf16, contiguous [T, H, D].
        q_THD = torch.randn(
            num_tokens, dims["H"], dims["D"], device="cuda", dtype=torch.bfloat16
        )
        q_THD.requires_grad_(True)
        tangent_THD = torch.randn_like(q_THD)
        return [q_THD], [tangent_THD]

    def scalars(self, case):
        return {"eps": EPS}

    def unsupported_inputs(self, backend):
        (q_THD,), _ = self.make_inputs(CASES[0])
        return [
            [q_THD.float()],  # fp32
            [q_THD.cpu()],  # not on CUDA
            [q_THD.transpose(0, 1)],  # not contiguous
            [q_THD[..., :64].contiguous()],  # D below ATen's vectorized sum
            [q_THD[..., :500].contiguous()],  # D not a multiple of 8
            [torch.cat([q_THD] * 5, dim=-1)],  # D past what a program holds
        ]

    def test_triton_bitwise_at_16k_tokens(self):
        # Every model's dims at 16k tokens, and fewer than 16 rows (one
        # token, one head), where ATen's sum takes another layout.
        cases = [(2**14, dims) for dims in op.MODEL_DIMS.values()]
        cases.append((1, {"H": 1, "D": 512}))
        for case in cases:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                self.assert_bitwise(
                    forward_backward(
                        self._op, primals, tangents, backend="triton", eps=EPS
                    ),
                    forward_backward(
                        op.native_deepseek_v4_q_rms_rescale, primals, tangents, eps=EPS
                    ),
                )

    def test_triton_non_contiguous_tangent(self):
        # A gradient that isn't contiguous runs native's backward ops.
        (q_THD,), (tangent_THD,) = self.make_inputs(CASES[0])
        tangent_THD = tangent_THD.transpose(0, 1).contiguous().transpose(0, 1)
        self.assertFalse(tangent_THD.is_contiguous())
        self.assert_bitwise(
            forward_backward(
                self._op, [q_THD], [tangent_THD], backend="triton", eps=EPS
            ),
            forward_backward(
                op.native_deepseek_v4_q_rms_rescale, [q_THD], [tangent_THD], eps=EPS
            ),
        )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _q_rms_rescale runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.deepseek_v4.attention import _q_rms_rescale

        primals, tangents = self.make_inputs(CASES[0])
        triton = op._triton_deepseek_v4_q_rms_rescale
        with mock.patch.object(
            op, "_triton_deepseek_v4_q_rms_rescale", wraps=triton
        ) as spy:
            with override_kernels({"deepseek_v4_q_rms_rescale": KERNEL}):
                got = forward_backward(_q_rms_rescale, primals, tangents, eps=EPS)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                inspect.unwrap(_q_rms_rescale), primals, tangents, eps=EPS
            ),
        )

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4 import attention

        # torchtitan before the override point (SherlockNoMad/torchtitan#14)
        # inlines the same expression in DeepSeekV4Attention.forward.
        reference = getattr(attention, "_q_rms_rescale", None)
        return None if reference is None else inspect.unwrap(reference)


if __name__ == "__main__":
    unittest.main()
