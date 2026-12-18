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
from torchtitan_kernels.kernels.inductor_triton.gated_residual_add_residuals import (
    REGION,
)

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestGatedResidualAddResiduals(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_add_residuals)
    NATIVE = staticmethod(op.native_gated_residual_add_residuals)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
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

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs it doesn't take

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

    def test_inductor_triton_close_to_native(self):
        # The output and the update and residual gradients are bitwise.
        # write_TS's gradient sums over D in Inductor's order: each entry
        # within one bf16 rounding step of native's, relative to the largest
        # (entries near 0 cancel). 16k tokens is where sums start to differ.
        for case in CASES + [(2**14, dims) for dims in op.MODEL_DIMS.values()]:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                *got, got_write = forward_backward(
                    op.gated_residual_add_residuals,
                    primals,
                    tangents,
                    backend="inductor_triton",
                )
                *want, want_write = forward_backward(
                    op.native_gated_residual_add_residuals, primals, tangents
                )
                self.assert_bitwise(got, want)
                atol = 2**-7 * want_write.abs().max().item()
                torch.testing.assert_close(
                    got_write, want_write, rtol=2**-7, atol=atol
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Each model's D runs its own
        # specialization, other Ds the symbolic one; a [T, C] tensor of 2^31
        # elements or more runs the int64-indexed copy, up to 1M tokens and
        # beyond.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for num_tokens, dim, name in [
            (2**12, 2048, "bf16"),
            (2**18, 2048, "bf16_int64_indexing"),
            (2**12, 2560, "bf16"),
            (2**18, 2560, "bf16_int64_indexing"),
            (2**20, 2560, "bf16_int64_indexing"),
            (2**12, 1032, "bf16_unaligned"),
            (2**20, 1032, "bf16_unaligned_int64_indexing"),
        ]:
            primals = [
                torch.empty(num_tokens, dim, **kw),
                torch.empty(num_tokens, 4 * dim, **kw),
                torch.empty(num_tokens, 4, **kw),
            ]
            with self.subTest(num_tokens=num_tokens, dim=dim):
                self.assertEqual(REGION.specialization(primals), name)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import Qwen38FlashNextBlock

        return inspect.unwrap(Qwen38FlashNextBlock.add_residuals)


if __name__ == "__main__":
    unittest.main()
