# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.attn_output_gate``."""

import inspect
import unittest
from unittest import mock

import torch
from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import attn_output_gate as op
from torchtitan_kernels.kernels.inductor_triton.attn_output_gate import recipe, REGION
from torchtitan_kernels.kernels.triton.attn_output_gate import kernels as triton_kernels

KERNEL = "torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate"


def _model_layout(model):
    return (
        "qsa" if model.startswith(("Qwen3.8 Flash Next ", "Qwen4-MoE ")) else "packed"
    )


# (num_tokens, num_heads, head_dim, layout), layout one of recipe.LAYOUTS:
# every model's case at a few token counts, then shapes no model uses.
CASES = list(
    dict.fromkeys(
        (t, dims["H"], dims["V"], _model_layout(model))
        for model, dims in op.MODEL_DIMS.items()
        for t in (256, 129, 2)
    )
) + [(2048, 4, 64, "packed"), (2, 3, 40, "packed"), (2, 3, 40, "qsa")]


class TestAttnOutputGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.attn_output_gate)
    NATIVE = staticmethod(op.native_attn_output_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims["H"], dims["V"], _model_layout(model))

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
        tangent = torch.randn(num_tokens, num_heads * head_dim, device="cuda")
        return primals, [tangent.to(dtype)]

    def slice_tokens(self, tensors, k):
        # The layout a k-token batch has: the default's dense copy, except
        # that a packed gate stays the second half of a [k, H, 2V]
        # projection. (A dense gate is a layout no model passes.)
        sliced = super().slice_tokens(tensors, k)
        for i, t in enumerate(tensors):
            if isinstance(t, torch.Tensor) and t.dim() == 3:
                _, num_heads, head_dim = t.shape
                if t.stride() == (num_heads * 2 * head_dim, 2 * head_dim, 1):
                    xq_gate_THC = t.new_empty(k, num_heads, 2 * head_dim)
                    sliced[i] = xq_gate_THC[..., head_dim:].copy_(t[:k])
        return sliced

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        return inspect.unwrap(Qwen35Attention._apply_output_gate)

    def unsupported_inputs(self, backend):
        if backend == "triton":
            return []  # the triton backend runs native on inputs its kernels don't take
        primals, _ = self.make_inputs((64, 4, 64, "packed"))
        out_HTV = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16)
        return [
            self.make_inputs((64, 4, 64, "packed"), dtype=torch.float16)[0],
            [out_HTV.transpose(0, 1), primals[1]],  # head-major out, packed gate
            # Both contiguous: no model passes this layout (Qwen3.5's gate is
            # packed, QSA's output head-major).
            [p.contiguous() for p in primals],
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, 4, 64, "packed"))[0],
            self.make_inputs((64, 1, 64, "packed"))[0],
        ]

    def test_triton_falls_back_to_native(self):
        # Both model layouts, one token, one head, head dims no model uses and
        # the layouts no model passes run the kernels; inputs they don't take
        # run native, through the triton backend too.
        native = op.native_attn_output_gate
        (out_THV, gate_THV), (grad_TD,) = self.make_inputs((64, 4, 64, "packed"))
        (qsa_out_THV, qsa_gate_THV), _ = self.make_inputs((64, 4, 64, "qsa"))
        cases = [
            ("Qwen3.5", self.make_inputs((256, 32, 256, "packed")), False),
            ("Qwen4-MoE", self.make_inputs((256, 16, 256, "qsa")), False),
            ("one token", self.make_inputs((1, 16, 256, "packed")), False),
            ("one head", self.make_inputs((64, 1, 256, "qsa")), False),
            ("V = 40", self.make_inputs((129, 3, 40, "qsa")), False),
            (
                "head-major out, packed gate",
                ([qsa_out_THV, gate_THV], [grad_TD]),
                False,
            ),
            (
                "both contiguous",
                ([out_THV, gate_THV.contiguous().requires_grad_()], [grad_TD]),
                False,
            ),
            (
                "fp16",
                self.make_inputs((64, 4, 64, "packed"), dtype=torch.float16),
                True,
            ),
            ("V = 2048", self.make_inputs((3, 2, 2048, "packed")), True),
        ]
        for name, (primals, tangents), uses_native in cases:
            with (
                self.subTest(name),
                mock.patch.object(op, "native_attn_output_gate", wraps=native) as spy,
            ):
                self.assertEqual(triton_kernels.covers(*primals), not uses_native)
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_every_bf16_value(self):
        # Every bf16 gate value (NaNs, infinities, subnormals, both zeros),
        # then every bf16 out_THV value and output gradient, in both model
        # layouts at the model head dim: bitwise with native, on each backend
        # that claims it. Then subnormal gate gradients, which round as ATen's
        # sigmoid backward orders its products: the triton backend (the
        # inductor_triton kernels order them as Inductor does,
        # a * (b * (1 - b)), which rounds differently in 3e-4 of these).
        native = op.native_attn_output_gate
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_heads, head_dim = 16, 256
        dim = num_heads * head_dim
        num_tokens = -(-(2**16) // dim)
        every = torch.arange(num_tokens * dim, device="cuda") % 2**16 - 2**15
        every_THV = (
            every.to(torch.int16)
            .view(torch.bfloat16)
            .view(num_tokens, num_heads, head_dim)
        )
        torch.manual_seed(0)
        random_THV = torch.randn(num_tokens, num_heads, head_dim, **kw)
        # sigmoid'(g) ~ 3e-7 times grad_sig ~ 4e-32: subnormal
        tiny = 256
        tiny_gate_THV = (
            (torch.randn(tiny, num_heads, head_dim, **kw).float() - 15)
            .clamp(-17, -13)
            .to(torch.bfloat16)
        )
        tiny_out_THV = (torch.randn(tiny, num_heads, head_dim, **kw).float() * 1e-9).to(
            torch.bfloat16
        )
        tiny_grad_TD = (torch.randn(tiny, dim, **kw).float() * 4e-23).to(torch.bfloat16)

        def placed(out_values, gate_values, layout):
            # the values, in the layout's out_THV and gate_THV
            if layout == "qsa":
                out = out_values.transpose(0, 1).contiguous().transpose(0, 1)
                gate = gate_values
            else:
                out = out_values
                xq_gate_THC = torch.cat(
                    [torch.randn_like(gate_values), gate_values], -1
                )
                gate = xq_gate_THC[..., head_dim:]
            return [out.detach().requires_grad_(), gate.detach().requires_grad_()]

        for layout in recipe.LAYOUTS:
            for name, out, gate, grad, case_backends in [
                (
                    "every gate",
                    random_THV,
                    every_THV,
                    random_THV.flip(0).flatten(1),
                    backends,
                ),
                (
                    "every out and gradient",
                    every_THV,
                    random_THV,
                    every_THV.flip(2).flatten(1),
                    backends,
                ),
                (
                    "subnormal gate gradients",
                    tiny_out_THV,
                    tiny_gate_THV,
                    tiny_grad_TD,
                    ["triton"],
                ),
            ]:
                primals = placed(out, gate, layout)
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

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_native_matches_torchtitan_at_model_dims(self):
        reference = self.torchtitan_reference()
        cases = dict.fromkeys(
            self.model_case(model, dims, 129) for model, dims in op.MODEL_DIMS.items()
        )
        for case in cases:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                self.assert_bitwise(
                    forward_backward(op.native_attn_output_gate, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )

    def test_one_specialization_per_layout(self):
        # The qsa layout's model head counts run their own specialization,
        # compiled with the head count constant.
        for case in CASES:
            num_heads, layout = case[1], case[3]
            name = "bf16" if layout == "packed" else "bf16_qsa"
            if layout == "qsa" and num_heads in (16, 24):
                name = f"bf16_qsa_h{num_heads}"
            primals, _ = self.make_inputs(case)
            self.assertEqual(REGION.specialization(primals), name)

    def test_cached_specialization_checks_offset(self):
        # specialization() remembers its answer per call layout. A gate that
        # differs from a remembered call only in its storage offset fails the
        # packed specialization's offset guard, so the answer isn't reused.
        (out_THV, gate_THV), _ = self.make_inputs((2048, 4, 64, "packed"))
        self.assertEqual(REGION.specialization([out_THV, gate_THV]), "bf16")
        at_offset_0 = gate_THV.as_strided(gate_THV.shape, gate_THV.stride(), 0)
        with self.assertRaises(ValueError):
            REGION.specialization([out_THV, at_offset_0])

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 2**31 elements each layout's
        # specialization indexes with int64 and runs them.
        kw = dict(device="meta", dtype=torch.bfloat16)
        out_THV = torch.empty(2**21, 4, 256, **kw)
        xq_gate_THC = torch.empty(2**21, 4, 512, **kw)
        out_HTV = torch.empty(4, 2**21, 256, **kw)
        for primals, name in [
            ([out_THV, xq_gate_THC[..., 256:]], "bf16"),
            ([out_HTV.transpose(0, 1), out_THV], "bf16_qsa"),
        ]:
            self.assertEqual(REGION.specialization(primals), name)

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _apply_output_gate runs the kernel inside
        # override_kernels and its own body outside it. Both give the same
        # bits, so count the region's calls.
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        primals, tangents = self.make_inputs((2048, 4, 64, "packed"))
        fn = Qwen35Attention._apply_output_gate
        with mock.patch.object(
            REGION, "specialization", wraps=REGION.specialization
        ) as specialization:
            with override_kernels({"qwen3_5_attn_output_gate": KERNEL}):
                got = forward_backward(fn, primals, tangents)
            forward_backward(fn, primals, tangents)
        specialization.assert_called_once()
        self.assert_bitwise(
            got, forward_backward(op.attn_output_gate, primals, tangents)
        )


if __name__ == "__main__":
    unittest.main()
