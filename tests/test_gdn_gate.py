# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gdn_gate``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import gdn_gate as op

# Models that keep A_log and dt_bias in bf16 (the others keep them in fp32).
_BF16_PARAMS = {"Qwen3.8-Flash-Next 125B-A6B-text", "Qwen4 35B-A3B"}

# (num_tokens, dims, A_log and dt_bias dtype): every model's dims at a few
# token counts.
CASES = [
    (t, dims, torch.bfloat16 if model in _BF16_PARAMS else torch.float32)
    for model, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
]


class TestGdnGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.gdn_gate)
    NATIVE = staticmethod(op.native_gdn_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2, 3)  # A_log_H, dt_bias_H

    def model_case(self, model, dims, num_tokens):
        return (
            num_tokens,
            dims,
            torch.bfloat16 if model in _BF16_PARAMS else torch.float32,
        )

    def make_inputs(self, case, seed=0):
        num_tokens, dims, param_dtype = case
        num_heads = dims["H"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        a_TH = torch.randn(num_tokens, num_heads, **kw).requires_grad_(True)
        b_TH = torch.randn(num_tokens, num_heads, **kw).requires_grad_(True)
        # torchtitan's A_log init: log(uniform(0.01, 16)); dt_bias starts at 1.
        A_log_H = torch.empty(num_heads, device="cuda").uniform_(0.01, 16.0).log_()
        dt_bias_H = 1.0 + 0.5 * torch.randn(num_heads, device="cuda")
        primals = [
            a_TH,
            b_TH,
            A_log_H.to(param_dtype).requires_grad_(True),
            dt_bias_H.to(param_dtype).requires_grad_(True),
        ]
        tangents = [
            torch.randn(num_tokens, num_heads, device="cuda"),  # g_TH is fp32
            torch.randn(num_tokens, num_heads, **kw),
        ]
        return primals, tangents

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.gdn import InnerGDN

        return inspect.unwrap(InnerGDN._compute_gdn_gates)


if __name__ == "__main__":
    unittest.main()
