# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.shared_expert_gate``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import shared_expert_gate as op

# (num_tokens, dims): every distinct model dims at a few token counts. Below
# 16 tokens ATen's sum over D gives each row more lanes (and from D = 8192
# two warps at 2 tokens): the triton backend's other layouts.
_DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())
CASES = [(t, dims) for dims in _DIMS for t in (256, 129, 2)]


class TestSharedExpertGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.shared_expert_gate)
    NATIVE = staticmethod(op.native_shared_expert_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        gate_T1 = torch.randn(num_tokens, 1, **kw).requires_grad_(True)
        out_TD = torch.randn(num_tokens, dims["D"], **kw).requires_grad_(True)
        return [gate_T1, out_TD], [torch.randn(num_tokens, dims["D"], **kw)]

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too. A gradient in another layout runs
        # native's backward ops inside the triton backend.
        (gate_T1, out_TD), (grad_TD,) = self.make_inputs(CASES[0])
        native = op.native_shared_expert_gate
        for name, primals, tangents, uses_native in [
            ("model case", [gate_T1, out_TD], [grad_TD], False),
            (
                "column-major gradient",
                [gate_T1, out_TD],
                [grad_TD.t().contiguous().t()],
                False,
            ),
            ("fp32 gate", [gate_T1.float(), out_TD], [grad_TD.float()], True),
            ("fp32 out", [gate_T1, out_TD.float()], [grad_TD.float()], True),
            (
                "column-major out",
                [gate_T1, out_TD.t().contiguous().t()],
                [grad_TD],
                True,
            ),
            (
                "D = 100",
                [gate_T1, out_TD[:, :100].contiguous()],
                [grad_TD[:, :100].contiguous()],
                True,
            ),
            ("no tokens", [gate_T1[:0], out_TD[:0]], [grad_TD[:0]], True),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_shared_expert_gate", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.moe import sigmoid_gate

        return inspect.unwrap(sigmoid_gate)


if __name__ == "__main__":
    unittest.main()
