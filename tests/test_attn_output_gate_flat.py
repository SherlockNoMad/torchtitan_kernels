# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.attn_output_gate_flat``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import attn_output_gate_flat as op

# (num_tokens, num_heads, head_dim, layout): every model's dims at a few token
# counts in both out_THV layouts (Kimi K3's varlen attention returns it
# token-major, Kimi K3.1's sparse attention head-major), then shapes no model
# uses.
CASES = [
    (t, h, v, layout)
    for h, v in dict.fromkeys((d["H"], d["V"]) for d in op.MODEL_DIMS.values())
    for layout in ("token_major", "head_major")
    for t in (256, 129, 2)
] + [(129, 3, 40, "head_major"), (2, 2, 8, "token_major")]


class TestAttnOutputGateFlat(OpContract, unittest.TestCase):
    OP = staticmethod(op.attn_output_gate_flat)
    NATIVE = staticmethod(op.native_attn_output_gate_flat)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (
            num_tokens,
            dims["H"],
            dims["V"],
            "head_major" if "K3.1" in model else "token_major",
        )

    def make_inputs(self, case, seed=0):
        num_tokens, num_heads, head_dim, layout = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # out_THV is the inner attention output: token-major contiguous, or the
        # transpose of a contiguous [H, T, V]; gate_TD is a projection output.
        if layout == "token_major":
            out_THV = torch.randn(num_tokens, num_heads, head_dim, **kw)
        else:
            out_THV = torch.randn(num_heads, num_tokens, head_dim, **kw).transpose(0, 1)
        gate_TD = torch.randn(num_tokens, num_heads * head_dim, **kw)
        tangent = torch.randn(num_tokens, num_heads * head_dim, **kw)
        return [out_THV.requires_grad_(True), gate_TD.requires_grad_(True)], [tangent]

    def torchtitan_reference(self):
        from torchtitan.models.kimi_k3.attention import KimiMLAAttention

        return inspect.unwrap(KimiMLAAttention._apply_output_gate)


if __name__ == "__main__":
    unittest.main()
