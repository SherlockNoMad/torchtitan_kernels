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

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestGatedResidualReadStreams(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_read_streams)
    NATIVE = staticmethod(op.native_gated_residual_read_streams)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        channels = dims["S"] * dims["D"]
        # The up projection's output and the normalized streams.
        read_logits_TC = torch.randn(num_tokens, channels, **kw).requires_grad_(True)
        x_norm_TC = torch.randn(num_tokens, channels, **kw).requires_grad_(True)
        tangent_TD = torch.randn(num_tokens, dims["D"], **kw)
        return [read_logits_TC, x_norm_TC, dims["S"]], [tangent_TD]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.read_streams)


if __name__ == "__main__":
    unittest.main()
