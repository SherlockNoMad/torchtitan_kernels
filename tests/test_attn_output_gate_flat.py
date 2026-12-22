# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.attn_output_gate_flat``."""

import inspect
import unittest
from unittest import mock

import torch
from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import attn_output_gate_flat as op
from torchtitan_kernels.kernels.inductor_triton.attn_output_gate_flat import (
    recipe,
    REGION,
)
from torchtitan_kernels.kernels.triton.attn_output_gate_flat import (
    kernels as triton_kernels,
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
        if backend == "triton":
            return []  # the triton backend runs native on inputs its kernels don't take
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

    def test_triton_falls_back_to_native(self):
        # Both model layouts, one token, one head and head dims no model uses
        # run the kernels; inputs they don't take run native, through the
        # triton backend too.
        native = op.native_attn_output_gate_flat
        (out_THV, gate_TD), (grad_TD,) = self.make_inputs((64, 4, 64, "token_major"))
        wide_THV = torch.randn(64, 4, 128, device="cuda", dtype=torch.bfloat16)
        cases = [
            ("Kimi K3", self.make_inputs((256, 96, 128, "token_major")), False),
            ("Kimi K3.1", self.make_inputs((256, 96, 128, "head_major")), False),
            ("one token", self.make_inputs((1, 96, 128, "head_major")), False),
            ("one head", self.make_inputs((64, 1, 64, "head_major")), False),
            ("V = 40", self.make_inputs((129, 3, 40, "head_major")), False),
            (
                "fp16",
                self.make_inputs((64, 4, 64, "token_major"), dtype=torch.float16),
                True,
            ),
            (
                "gate [D, T] in memory",
                ([out_THV, gate_TD.t().contiguous().t()], [grad_TD]),
                True,
            ),
            (
                "out_THV a slice of [T, H, 2V]",
                ([wide_THV[..., :64].requires_grad_(), gate_TD], [grad_TD]),
                True,
            ),
            ("V = 2048", self.make_inputs((3, 2, 2048, "token_major")), True),
        ]
        for name, (primals, tangents), uses_native in cases:
            with (
                self.subTest(name),
                mock.patch.object(
                    op, "native_attn_output_gate_flat", wraps=native
                ) as spy,
            ):
                self.assertEqual(triton_kernels.covers(*primals), not uses_native)
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_every_bf16_value(self):
        # Every bf16 gate value (NaNs, infinities, subnormals, both zeros),
        # then every bf16 out_THV value and output gradient, in both layouts
        # at the model head shape: bitwise with native, on each backend that
        # claims it. Then subnormal gate gradients, which round as ATen's
        # sigmoid backward orders its products: the triton backend (the
        # inductor_triton kernels order them as Inductor does,
        # a * (b * (1 - b)), which rounds differently in 3e-4 of these).
        native = op.native_attn_output_gate_flat
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        kw = dict(device="cuda", dtype=torch.bfloat16)
        (dims,) = {(d["H"], d["V"]) for d in op.MODEL_DIMS.values()}
        num_heads, head_dim = dims
        dim = num_heads * head_dim
        num_tokens = -(-(2**16) // dim)
        every = torch.arange(num_tokens * dim, device="cuda") % 2**16 - 2**15
        every_TD = every.to(torch.int16).view(torch.bfloat16).reshape(num_tokens, dim)
        torch.manual_seed(0)
        random_TD = torch.randn(num_tokens, dim, **kw)
        # sigmoid'(g) ~ 3e-7 times grad_sig ~ 4e-32: subnormal
        tiny_num_tokens = 256
        tiny_gate_TD = (
            (torch.randn(tiny_num_tokens, dim, **kw).float() - 15)
            .clamp(-17, -13)
            .to(torch.bfloat16)
        )
        tiny_out_TD = (torch.randn(tiny_num_tokens, dim, **kw).float() * 1e-9).to(
            torch.bfloat16
        )
        tiny_grad_TD = (torch.randn(tiny_num_tokens, dim, **kw).float() * 4e-23).to(
            torch.bfloat16
        )

        def out_THV(values_TD, layout):
            num_tokens = values_TD.shape[0]
            values_THV = values_TD.view(num_tokens, num_heads, head_dim)
            if layout == "head_major":
                # the same values, held [H, T, V]
                return values_THV.transpose(0, 1).contiguous().transpose(0, 1)
            return values_THV

        for layout in recipe.LAYOUTS:
            for name, out_TD, gate, grad, case_backends in [
                ("every gate", random_TD, every_TD, random_TD.flip(0), backends),
                (
                    "every out and gradient",
                    every_TD,
                    random_TD,
                    every_TD.flip(1),
                    backends,
                ),
                (
                    "subnormal gate gradients",
                    tiny_out_TD,
                    tiny_gate_TD,
                    tiny_grad_TD,
                    ["triton"],
                ),
            ]:
                primals = [
                    out_THV(out_TD, layout).detach().requires_grad_(),
                    gate.detach().requires_grad_(),
                ]
                want = forward_backward(native, primals, [grad])
                self.assertTrue(triton_kernels.covers(*primals))
                if name == "subnormal gate gradients":
                    grad_gate = want[2].float().abs()
                    self.assertTrue(((grad_gate > 0) & (grad_gate < 2**-126)).any())
                for backend in case_backends:
                    with self.subTest(layout=layout, case=name, backend=backend):
                        self.assert_bitwise(
                            forward_backward(
                                self._op, primals, [grad], backend=backend
                            ),
                            want,
                        )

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
