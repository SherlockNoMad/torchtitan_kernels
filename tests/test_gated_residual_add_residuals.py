# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_add_residuals``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import gated_residual_add_residuals as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestGatedResidualAddResiduals(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_add_residuals)
    NATIVE = staticmethod(op.native_gated_residual_add_residuals)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_streams, dim = dims["S"], dims["D"]
        update_TD = torch.randn(num_tokens, dim, **kw).requires_grad_(True)
        residual_TC = torch.randn(num_tokens, num_streams * dim, **kw)
        residual_TC.requires_grad_(True)
        # Write gates are 2 * sigmoid(logits), in (0, 2).
        write_TS = 2 * torch.randn(num_tokens, num_streams, **kw).sigmoid()
        write_TS.requires_grad_(True)
        tangent_TC = torch.randn(num_tokens, num_streams * dim, **kw)
        return [update_TD, residual_TC, write_TS], [tangent_TC]

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels, as do fewer than 4 tokens (ATen
        # gives fewer than 16 rows of D more lanes each) and other D within
        # the kernels' range; other inputs run native, through the triton
        # backend too.
        native = op.native_gated_residual_add_residuals
        (update_TD, residual_TC, write_TS), (tangent_TC,) = self.make_inputs(CASES[0])
        dims = CASES[0][1]
        two_streams = {"S": 2, "D": dims["D"]}
        for name, (primals, tangents), uses_native in [
            ("model case", self.make_inputs(CASES[0]), False),
            ("one token", self.make_inputs((1, dims)), False),
            ("three tokens", self.make_inputs((3, dims)), False),
            ("D = 264", self.make_inputs((129, {"S": 4, "D": 264})), False),
            ("D = 4096", self.make_inputs((33, {"S": 4, "D": 4096})), False),
            ("D = 4104", self.make_inputs((33, {"S": 4, "D": 4104})), True),
            ("two streams", self.make_inputs((129, two_streams)), True),
            (
                "fp32 update",
                ([update_TD.float(), residual_TC, write_TS], [tangent_TC]),
                True,
            ),
            (
                "column-major residual",
                ([update_TD, residual_TC.t().contiguous().t(), write_TS], [tangent_TC]),
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_gated_residual_add_residuals", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_triton_negative_zero_tangent(self):
        # ATen's sum over the streams starts from +0, so four -0 products give
        # +0, and so does the sum over D.
        for case in [CASES[0], (3, CASES[0][1])]:
            with self.subTest(case=case):
                primals, (tangent_TC,) = self.make_inputs(case)
                tangents = [torch.full_like(tangent_TC, -0.0)]
                got = forward_backward(self._op, primals, tangents, backend="triton")
                want = forward_backward(
                    op.native_gated_residual_add_residuals, primals, tangents
                )
                self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import Qwen38FlashNextBlock

        return inspect.unwrap(Qwen38FlashNextBlock.add_residuals)


if __name__ == "__main__":
    unittest.main()
