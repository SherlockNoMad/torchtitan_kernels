# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gdn_gate``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import gdn_gate as op
from torchtitan_kernels.kernels.inductor_triton.gdn_gate import recipe, REGION

# (num_tokens, dims, A_log and dt_bias dtype): every model's dims at a few
# token counts.
CASES = [
    (t, dims, op.PARAM_DTYPES[model])
    for model, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
] + [
    # Above the large-token specializations' boundary, so the batch-invariance
    # test compares token outputs across it.
    (recipe.LARGE_TOKENS + 4, {"H": 16}, dtype)
    for dtype in (torch.float32, torch.bfloat16)
]


class TestGdnGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.gdn_gate)
    NATIVE = staticmethod(op.native_gdn_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (2, 3)  # A_log_H, dt_bias_H

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, op.PARAM_DTYPES[model])

    def make_inputs(self, case, seed=0):
        num_tokens, dims, param_dtype = case
        num_heads = dims["H"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        primals = recipe.make_primals(
            num_tokens=num_tokens, num_heads=num_heads, param_dtype=param_dtype
        )
        tangents = [
            torch.randn(num_tokens, num_heads, device="cuda"),  # g_TH is fp32
            torch.randn(num_tokens, num_heads, **kw),
        ]
        return primals, tangents

    def unsupported_inputs(self, backend):
        a_TH, b_TH, A_log_H, dt_bias_H = self.make_inputs(CASES[0])[0]
        return [
            [a_TH.float(), b_TH, A_log_H, dt_bias_H],
            [a_TH, b_TH, A_log_H.half(), dt_bias_H.half()],
            # Mixed parameter dtypes: no model has them.
            [a_TH, b_TH, A_log_H, dt_bias_H.bfloat16()],
            [a_TH.t().contiguous().t(), b_TH, A_log_H, dt_bias_H],
        ]

    def test_inductor_triton_close_to_native(self):
        # The outputs and a_TH's and b_TH's gradients are per token and match
        # native bit for bit. The parameter gradients sum over tokens in
        # Inductor's order: they agree to fp32 rounding, relative to each
        # one's largest entry (sums near 0 cancel).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    op.gdn_gate, primals, tangents, backend="inductor_triton"
                )
                want = forward_backward(op.native_gdn_gate, primals, tangents)
                self.assert_bitwise(got[:4], want[:4])
                for g, w in zip(got[4:], want[4:], strict=True):
                    atol = 1e-5 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=1.3e-6, atol=atol)

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.gdn import InnerGDN

        return inspect.unwrap(InnerGDN._compute_gdn_gates)


if __name__ == "__main__":
    unittest.main()
