# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mxfp8_linear_quantize_1x32``."""

import importlib.util
import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import mxfp8_linear_quantize_1x32 as op

# TorchAO's MXFP8 cast, the native reference, runs on compute capability 10.0+.
HAS_MXFP8_CAST = (
    importlib.util.find_spec("torchao") is not None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() >= (10, 0)
)

# (num_tokens, dims): every distinct cast at a few token counts. 33 and 1 pad
# to 32-row blocks, and leave the swizzled scales' 128-row tiles part empty.
_DIMS = {repr(d): d for d in op.MODEL_DIMS.values()}.values()
CASES = [(t, dims) for dims in _DIMS for t in (256, 33, 1)]


@unittest.skipUnless(HAS_MXFP8_CAST, "needs TorchAO and compute capability 10.0+")
class TestMxfp8LinearQuantize1x32(OpContract, unittest.TestCase):
    OP = staticmethod(op.mxfp8_linear_quantize_1x32)
    NATIVE = staticmethod(op.native_mxfp8_linear_quantize_1x32)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        k = dims["K"]
        torch.manual_seed(seed)
        # Activations or gradients, bf16. Each 1x32 block gets its own power
        # of two, so blocks' scales differ; a few blocks are tiny enough for
        # E8M0's smallest scale (e = 0), and a few are zero.
        x_MK = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16)
        exponents = torch.randint(-24, 9, (num_tokens, k // 32), device="cuda")
        draw = torch.rand(exponents.shape, device="cuda")
        exponents[draw < 0.01] = -122
        block_scales = torch.exp2(exponents.float())
        block_scales[draw > 0.99] = 0.0
        x_MK = (x_MK.float() * block_scales.repeat_interleave(32, dim=1)).bfloat16()
        # The cast runs with autograd off: no gradient.
        return [x_MK], [None] * 4

    def scalars(self, case):
        _, dims = case
        return {"rowwise": dims["rowwise"], "colwise": dims["colwise"]}

    def torchtitan_reference(self):
        try:
            from torchtitan.quantization.mxfp8 import linear
        except ImportError:  # torchtitan without TorchAO's MXFP8 kernels
            return None

        # torchtitan before the override point (SherlockNoMad/torchtitan#20)
        # inlines the same calls in _MXFP8LinearFunction.
        reference = getattr(linear, "_quantize_mxfp8_1x32", None)
        return None if reference is None else inspect.unwrap(reference)


if __name__ == "__main__":
    unittest.main()
