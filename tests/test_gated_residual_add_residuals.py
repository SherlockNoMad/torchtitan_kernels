# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_add_residuals``."""

import inspect
import unittest

import torch

from contract import OpContract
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

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import Qwen38FlashNextBlock

        return inspect.unwrap(Qwen38FlashNextBlock.add_residuals)


if __name__ == "__main__":
    unittest.main()
