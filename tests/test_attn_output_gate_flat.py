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
    for layout in recipe.LAYOUTS
    for t in (256, 129, 2)
] + [(129, 3, 40, "head_major"), (2, 2, 8, "token_major")]


class TestAttnOutputGateFlat(OpContract, unittest.TestCase):
    OP = staticmethod(op.attn_output_gate_flat)
    NATIVE = staticmethod(op.native_attn_output_gate_flat)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        return (
            num_tokens,
            dims["H"],
            dims["V"],
            "head_major" if "K3.1" in model else "token_major",
        )

    def make_inputs(self, case, seed=0, dtype=torch.bfloat16):
        num_tokens, num_heads, head_dim, layout = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=dtype,
            layout=layout,
        )
        tangent = torch.randn(
            num_tokens, num_heads * head_dim, device="cuda", dtype=dtype
        )
        return primals, [tangent]

    def torchtitan_reference(self):
        from torchtitan.models.kimi_k3.attention import KimiMLAAttention

        return inspect.unwrap(KimiMLAAttention._apply_output_gate)

    def unsupported_inputs(self, backend):
        out_THV, gate_TD = self.make_inputs((64, 4, 64, "token_major"))[0]
        return [
            self.make_inputs((64, 4, 64, "token_major"), dtype=torch.float16)[0],
            [out_THV, gate_TD.t().contiguous().t()],  # feature-major gate
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, 4, 64, "token_major"))[0],
            self.make_inputs((64, 1, 64, "head_major"))[0],
        ]

    def test_specialization_per_layout_and_head_shape(self):
        names = {"token_major": "bf16", "head_major": "bf16_head_major"}
        model_shapes = {(d["H"], d["V"]) for d in op.MODEL_DIMS.values()}
        for case in CASES:
            primals, _ = self.make_inputs(case)
            num_heads, head_dim, layout = case[1:]
            name = names[layout]
            if (num_heads, head_dim) in model_shapes:
                name += f"_h{num_heads}_v{head_dim}"
            self.assertEqual(REGION.specialization(primals), name)

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Each specialization indexes with int64, so
        # it runs past 2**31 elements too.
        kw = dict(device="meta", dtype=torch.bfloat16)
        num_tokens = 2**31 // (96 * 128) + 1
        out_THV = torch.empty(num_tokens, 96, 128, **kw)
        out_HTV = torch.empty(96, num_tokens, 128, **kw)
        gate_TD = torch.empty(num_tokens, 96 * 128, **kw)
        for primals, name in [
            ([out_THV, gate_TD], "bf16_h96_v128"),
            ([out_HTV.transpose(0, 1), gate_TD], "bf16_head_major_h96_v128"),
            ([out_THV[:-1], gate_TD[:-1]], "bf16_h96_v128"),
        ]:
            self.assertEqual(REGION.specialization(primals), name)


if __name__ == "__main__":
    unittest.main()
