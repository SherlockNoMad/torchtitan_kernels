# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_mix_activation``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import gated_residual_mix_activation as op
from torchtitan_kernels.kernels.inductor_triton.gated_residual_mix_activation import (
    recipe,
    REGION,
)

NUM_STREAMS = 4

# (num_tokens, rank, width): every model's dims at a few token counts, down_TR
# a column slice of torchtitan_recipes' FusedGatedResidual projection
# (width: recipe.padded_width) and contiguous (width == rank), then shapes no
# model uses. At 4096 tokens default torch.compile's gradient differs from
# native in a few elements (test_compile_options).
CASES = [
    (t, r, w)
    for r in dict.fromkeys(d["R"] for d in op.MODEL_DIMS.values())
    for w in (recipe.padded_width(r), r)
    for t in (4096, 256, 129, 2)
] + [(129, 3, 3), (2, 2, 2), (129, 3, 20)]


class TestGatedResidualMixActivation(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_mix_activation)
    NATIVE = staticmethod(op.native_gated_residual_mix_activation)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does (accurate exp and division, bf16
    # rounding between ops); default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        # The models' recipes run FusedGatedResidual: a column slice in every
        # layer, contiguous only in the last mixer.
        return (num_tokens, dims["R"], recipe.padded_width(dims["R"]))

    def make_inputs(self, case, seed=0):
        num_tokens, rank, width = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(num_tokens=num_tokens, rank=rank, width=width)
        tangent = torch.randn(num_tokens, rank, device="cuda", dtype=torch.bfloat16)
        return primals, [tangent]

    def unsupported_inputs(self, backend):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        return [
            [torch.randn(64, 32, **kw).half(), NUM_STREAMS],
            [torch.randn(32, 64, **kw).t(), NUM_STREAMS],  # rank-major
            [torch.randn(64, 32, **kw), 2],  # another num_streams
        ]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.mix_activation)


if __name__ == "__main__":
    unittest.main()
