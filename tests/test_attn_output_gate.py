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
    # TODO: no model passes a contiguous gate (Qwen3.5's is packed, QSA's
    # output head-major); delete this kernel or add the model that needs it.
    UNRUN_KERNELS = ("bf16_contiguous_gate",)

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

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        return inspect.unwrap(Qwen35Attention._apply_output_gate)

    def unsupported_inputs(self, backend):
        primals, _ = self.make_inputs((64, 4, 64, "packed"))
        out_HTV = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16)
        return [
            self.make_inputs((64, 4, 64, "packed"), dtype=torch.float16)[0],
            [out_HTV.transpose(0, 1), primals[1]],  # head-major out, packed gate
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, 4, 64, "packed"))[0],
            self.make_inputs((64, 1, 64, "packed"))[0],
        ]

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
        names = {"packed": "bf16", "qsa": "bf16_qsa"}
        for case in CASES:
            primals, _ = self.make_inputs(case)
            self.assertEqual(REGION.specialization(primals), names[case[3]])
            dense = [p.contiguous() for p in primals]
            self.assertEqual(REGION.specialization(dense), "bf16_contiguous_gate")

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
        # Shapes only: meta tensors. 2**31 elements overflow the int32
        # specializations' indexing, a guard they check, so the int64 ones run.
        kw = dict(device="meta", dtype=torch.bfloat16)
        out_THV = torch.empty(2**21, 4, 256, **kw)
        xq_gate_THC = torch.empty(2**21, 4, 512, **kw)
        out_HTV = torch.empty(4, 2**21, 256, **kw)
        for primals, name in [
            ([out_THV, xq_gate_THC[..., 256:]], "bf16_int64_indexing"),
            ([out_THV, out_THV], "bf16_contiguous_gate_int64_indexing"),
            ([out_HTV.transpose(0, 1), out_THV], "bf16_qsa_int64_indexing"),
        ]:
            self.assertEqual(REGION.specialization(primals), name)

    def test_contiguous_gate(self):
        # A contiguous gate (as from a separate gate projection) runs its own
        # specialization: the packed one is compiled for a head stride != V.
        primals, tangents = self.make_inputs((2048, 4, 64, "contiguous_gate"))
        self.assertEqual(REGION.specialization(primals), "bf16_contiguous_gate")
        self.assert_bitwise(
            forward_backward(op.attn_output_gate, primals, tangents),
            forward_backward(op.native_attn_output_gate, primals, tangents),
        )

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
