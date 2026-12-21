# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_write_gates``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import gated_residual_write_gates as op
from torchtitan_kernels.kernels.inductor_triton.gated_residual_write_gates import (
    recipe,
    REGION,
)

# (num_tokens, num_streams, offset, width): every model's dims at a few token
# counts, inject_TS columns R:R + S of torchtitan_recipes' FusedGatedResidual
# projection (width: recipe.padded_width) and contiguous (offset 0, width ==
# S), then a slice no model uses.
CASES = list(
    dict.fromkeys(
        (t, d["S"], o, w)
        for d in op.MODEL_DIMS.values()
        for o, w in ((d["R"], recipe.padded_width(d["R"], d["S"])), (0, d["S"]))
        for t in (256, 129, 2)
    )
) + [(129, 4, 1, 7)]


class TestGatedResidualWriteGates(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_write_gates)
    NATIVE = staticmethod(op.native_gated_residual_write_gates)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        # The models' recipes run FusedGatedResidual, which slices inject_TS.
        width = recipe.padded_width(dims["R"], dims["S"])
        return (num_tokens, dims["S"], dims["R"], width)

    def make_inputs(self, case, seed=0):
        num_tokens, num_streams, offset, width = case
        torch.manual_seed(seed)
        inject_TS, _ = recipe.make_primals(
            num_tokens=num_tokens, streams=num_streams, offset=offset, width=width
        )
        tangent = torch.randn(
            num_tokens, num_streams, device="cuda", dtype=torch.bfloat16
        )
        return [inject_TS, num_streams], [tangent]

    def unsupported_inputs(self, backend):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        return [
            [torch.randn(64, 4, **kw).half(), 4],
            [torch.randn(4, 64, **kw).t(), 4],  # stream-major
            [torch.randn(64, 16, **kw)[:, 2:5], 4],  # a slice of 3 streams
            [torch.randn(64, 4, **kw), 2],  # another num_streams
        ]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.write_gates)


if __name__ == "__main__":
    unittest.main()
