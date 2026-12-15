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
from torchtitan_kernels.kernels.inductor_triton.attn_output_gate_flat import (
    recipe,
    REGION,
)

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
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, num_heads, head_dim, layout = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            layout=layout,
        )
        tangent = torch.randn(num_tokens, num_heads * head_dim, device="cuda")
        return primals, [tangent.to(torch.bfloat16)]

    def torchtitan_reference(self):
        from torchtitan.models.kimi_k3.attention import KimiMLAAttention

        return inspect.unwrap(KimiMLAAttention._apply_output_gate)

    def unsupported_inputs(self, backend):
        primals, _ = self.make_inputs((64, 4, 128, "token_major"))
        return [
            [p.detach().half() for p in primals],  # no fp16 specialization
            [primals[0], primals[1].t().contiguous().t()],  # column-major gate
            self.make_inputs((1, 4, 128, "token_major"))[0],  # T < 2
        ]

    def test_specializations(self):
        for case in CASES:
            primals, _ = self.make_inputs(case)
            spec = "bf16" if case[-1] == "token_major" else "bf16_head_major"
            self.assertEqual(REGION.specialization(primals), spec)


if __name__ == "__main__":
    unittest.main()
