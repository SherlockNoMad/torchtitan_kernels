# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_read_streams``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import gated_residual_read_streams as op
from torchtitan_kernels.kernels.inductor_triton.gated_residual_read_streams import (
    recipe,
    REGION,
)

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestGatedResidualReadStreams(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_read_streams)
    NATIVE = staticmethod(op.native_gated_residual_read_streams)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        assert dims["S"] == recipe.NUM_STREAMS
        primals = recipe.make_primals(num_tokens=num_tokens, dim=dims["D"])
        tangent_TD = torch.randn(
            num_tokens, dims["D"], device="cuda", dtype=torch.bfloat16
        )
        return primals, [tangent_TD]

    def unsupported_inputs(self, backend):
        read_logits_TC, x_norm_TC, _ = self.make_inputs(CASES[0])[0]
        return [[read_logits_TC, x_norm_TC, 2]]  # another num_streams

    def uncovered_inputs(self, backend):
        (read_logits_TC, x_norm_TC, _), (tangent_TD,) = self.make_inputs(CASES[0])
        return [
            ([read_logits_TC.float(), x_norm_TC.float(), 4], [tangent_TD.float()]),
            ([read_logits_TC.t().contiguous().t(), x_norm_TC, 4], [tangent_TD]),
            # A D no model uses, and one token.
            self.make_inputs((129, {"S": 4, "D": 64})),
            self.make_inputs((1, CASES[0][1])),
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors up to 1M tokens. The specializations index
        # with int64, so the per-D one runs inputs of 2^31 elements or more.
        for num_tokens, dim, name in [
            (2**20, 2560, "bf16_2560"),
            (2**20, 2048, "bf16_2048"),
            (2**18, 2048, "bf16_2048"),
            (2**18 - 1, 2048, "bf16_2048"),
        ]:
            x_TC = torch.empty(num_tokens, 4 * dim, device="meta", dtype=torch.bfloat16)
            with self.subTest(num_tokens=num_tokens, dim=dim):
                self.assertEqual(REGION.specialization([x_TC, x_TC, 4]), name)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.read_streams)


if __name__ == "__main__":
    unittest.main()
