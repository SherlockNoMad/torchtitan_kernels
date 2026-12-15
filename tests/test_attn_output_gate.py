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

# (num_tokens, num_heads, head_dim): every model's dims at a few token counts,
# then shapes no model uses.
CASES = [
    (t, h, v)
    for h, v in dict.fromkeys((d["H"], d["V"]) for d in op.MODEL_DIMS.values())
    for t in (256, 129, 2)
] + [(2048, 4, 64), (2, 3, 40)]


class TestAttnOutputGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.attn_output_gate)
    NATIVE = staticmethod(op.native_attn_output_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims["H"], dims["V"])

    def make_inputs(self, case, seed=0, dtype=torch.bfloat16):
        num_tokens, num_heads, head_dim = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens, num_heads=num_heads, head_dim=head_dim, dtype=dtype
        )
        tangent = torch.randn(num_tokens, num_heads * head_dim, device="cuda")
        return primals, [tangent.to(dtype)]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        return inspect.unwrap(Qwen35Attention._apply_output_gate)

    def unsupported_inputs(self, backend):
        primals, _ = self.make_inputs((64, 4, 64))
        out_HTV = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16)
        return [
            self.make_inputs((64, 4, 64), dtype=torch.float16)[0],  # no fp16
            [out_HTV.transpose(0, 1), primals[1]],  # head-major out_THV
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, 4, 64))[0],
            self.make_inputs((64, 1, 64))[0],
        ]

    def test_specializations(self):
        # A model's head shape runs its own specialization if generate kept
        # one, else the generic one for the gate layout.
        for num_tokens, num_heads, head_dim in CASES:
            primals, _ = self.make_inputs((num_tokens, num_heads, head_dim))
            dense = [p.contiguous() for p in primals]
            for inputs, layout in ((primals, ""), (dense, "_contiguous_gate")):
                model = f"bf16_h{num_heads}_v{head_dim}{layout}"
                want = model if model in REGION.specializations else f"bf16{layout}"
                self.assertEqual(REGION.specialization(inputs), want)

    def test_int64_indexing(self):
        # Shapes only: meta tensors. 2**31 elements overflow the int32
        # specializations' indexing, a guard they check, so the int64 ones run.
        out_THV = torch.empty(2**21, 4, 256, device="meta", dtype=torch.bfloat16)
        xq_gate_THC = torch.empty(2**21, 4, 512, device="meta", dtype=torch.bfloat16)
        self.assertEqual(
            REGION.specialization([out_THV, xq_gate_THC[..., 256:]]),
            "bf16_int64_indexing",
        )
        self.assertEqual(
            REGION.specialization([out_THV, out_THV]),
            "bf16_contiguous_gate_int64_indexing",
        )

    def test_contiguous_gate(self):
        # A contiguous gate (as from a separate gate projection) runs its own
        # specialization: the strided one is compiled for a head stride != V.
        primals, tangents = self.make_inputs((2048, 4, 64))
        primals = [primals[0], primals[1].detach().contiguous().requires_grad_()]
        self.assertEqual(REGION.specialization(primals), "bf16_contiguous_gate")
        self.assert_every_launch_config_bitwise(primals, tangents)

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _apply_output_gate runs the kernel inside
        # override_kernels and its own body outside it. Both give the same
        # bits, so count the op calls.
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        primals, tangents = self.make_inputs((2048, 4, 64))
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
