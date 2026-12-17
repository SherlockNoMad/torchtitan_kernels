# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.shared_expert_gate``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import shared_expert_gate as op
from torchtitan_kernels.kernels.inductor_triton.shared_expert_gate import recipe, REGION

# (num_tokens, dims): every distinct model dims at a few token counts, then
# shapes no model uses.
_DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())
CASES = [(t, dims) for dims in _DIMS for t in (256, 129, 2)] + [
    (7, {"D": 40}),
    (5, {"D": 2}),
]


class TestSharedExpertGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.shared_expert_gate)
    NATIVE = staticmethod(op.native_shared_expert_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(num_tokens=num_tokens, model_dim=dims["D"])
        tangent_TD = torch.randn(
            num_tokens, dims["D"], device="cuda", dtype=torch.bfloat16
        )
        return primals, [tangent_TD]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.moe import sigmoid_gate

        return inspect.unwrap(sigmoid_gate)

    def unsupported_inputs(self, backend):
        gate_T1, out_TD = self.make_inputs((64, {"D": 256}))[0]
        return [
            [gate_T1.half(), out_TD.half()],
            [gate_T1, out_TD.t().contiguous().t()],  # column-major out
            # Inductor compiles each symbolic size as >= 2.
            [gate_T1[:1], out_TD[:1]],
            [gate_T1, out_TD[:, :1]],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Each model D runs its pinned pair: 2^31
        # elements of out_TD fail the int32 specialization's guards, so its
        # int64 copy runs, up to 1M tokens. Other Ds run the D-symbolic pair.
        for num_tokens, model_dim, name in [
            (2**18, 4096, "bf16_4096"),
            (2**18, 8192, "bf16_8192_int64_indexing"),
            (2**20, 8192, "bf16_8192_int64_indexing"),
            (2**20, 2048, "bf16_2048_int64_indexing"),
            (2**20 - 1, 2048, "bf16_2048"),
            (2**12, 40, "bf16"),
            (2**22, 1000, "bf16_int64_indexing"),
        ]:
            with self.subTest(num_tokens=num_tokens, model_dim=model_dim):
                kw = dict(device="meta", dtype=torch.bfloat16)
                primals = [
                    torch.empty(num_tokens, 1, **kw),
                    torch.empty(num_tokens, model_dim, **kw),
                ]
                self.assertEqual(REGION.specialization(primals), name)

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: the gate gradient sums each token's D products in
        # Inductor's order. The output and out_TD's gradient are bitwise; the
        # gate gradient rounds the fp32 sum to bf16, so a few differ by one
        # bf16 step.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    op.shared_expert_gate, primals, tangents, backend="inductor_triton"
                )
                want = forward_backward(op.native_shared_expert_gate, primals, tangents)
                out_TD, grad_gate_T1, grad_out_TD = got
                self.assert_bitwise([out_TD, grad_out_TD], [want[0], want[2]])
                torch.testing.assert_close(grad_gate_T1, want[1])


if __name__ == "__main__":
    unittest.main()
