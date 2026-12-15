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

# (num_tokens, num_heads, head_dim, layout). The inductor_triton kernel has
# specializations for 16 heads of 256 (Qwen3.5 4B, 9B and 35B-A3B, Qwen3.6
# 35B-A3B, Qwen4-MoE) and 4 heads of 64 (the debug model) only, so every
# backend runs at those; test_native_matches_torchtitan_at_model_dims covers
# every model's dims.
# TODO: generate the kernel with every dim dynamic, then take CASES from
# MODEL_DIMS.
CASES = [(t, h, v, "packed") for h, v in ((16, 256), (4, 64)) for t in (256, 129, 2)]


class TestAttnOutputGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.attn_output_gate)
    NATIVE = staticmethod(op.native_attn_output_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        layout = (
            "qsa"
            if model.startswith(("Qwen3.8 Flash Next ", "Qwen4-MoE "))
            else "packed"
        )
        return (num_tokens, dims["H"], dims["V"], layout)

    def make_inputs(self, case, seed=0, dtype=torch.bfloat16):
        num_tokens, num_heads, head_dim, layout = case
        torch.manual_seed(seed)
        if layout == "qsa":
            kw = dict(device="cuda", dtype=dtype, requires_grad=True)
            out = torch.randn(num_heads, num_tokens, head_dim, **kw).transpose(0, 1)
            gate = torch.randn(num_tokens, num_heads, head_dim, **kw)
            primals = [out, gate]
        else:
            primals = recipe.make_primals(
                num_tokens=num_tokens,
                num_heads=num_heads,
                head_dim=head_dim,
                dtype=dtype,
            )
        tangent = torch.randn(num_tokens, num_heads * head_dim, device="cuda")
        return primals, [tangent.to(dtype)]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        return inspect.unwrap(Qwen35Attention._apply_output_gate)

    def unsupported_inputs(self, backend):
        return [
            self.make_inputs((64, 4, 64, "packed"), dtype=torch.float16)[0],
            self.make_inputs((64, 8, 256, "packed"))[0],  # Qwen3.5 0.8B, 2B
            self.make_inputs((64, 16, 256, "qsa"))[0],  # head-major out_THV
            self.make_inputs((1, 4, 64, "packed"))[0],  # Inductor compiled T >= 2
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

    def test_specializations(self):
        # The token dim is symbolic: one specialization covers every count.
        for case in CASES:
            _, num_heads, head_dim, _ = case
            primals, _ = self.make_inputs(case)
            self.assertEqual(
                REGION.specialization(primals), f"h{num_heads}_v{head_dim}_bf16"
            )

    def test_contiguous_gate(self):
        # The gate's head stride is symbolic, so a contiguous gate (as from a
        # separate gate projection) runs the same specialization.
        primals, tangents = self.make_inputs((2048, 4, 64, "packed"))
        primals = [primals[0], primals[1].contiguous()]
        self.assertEqual(REGION.specialization(primals), "h4_v64_bf16")
        self.assert_bitwise(
            forward_backward(op.attn_output_gate, primals, tangents),
            forward_backward(op.native_attn_output_gate, primals, tangents),
        )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _apply_output_gate runs the kernel inside
        # override_kernels and its own body outside it. Both give the same
        # bits, so count the op calls.
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        primals, tangents = self.make_inputs((2048, 4, 64, "packed"))
        fn = Qwen35Attention._apply_output_gate
        with mock.patch.object(
            REGION, "forward_op", wraps=REGION.forward_op
        ) as forward_op:
            with override_kernels({"qwen3_5_attn_output_gate": KERNEL}):
                got = forward_backward(fn, primals, tangents)
            forward_backward(fn, primals, tangents)
        forward_op.assert_called_once()
        self.assert_bitwise(
            got, forward_backward(op.attn_output_gate, primals, tangents)
        )


if __name__ == "__main__":
    unittest.main()
