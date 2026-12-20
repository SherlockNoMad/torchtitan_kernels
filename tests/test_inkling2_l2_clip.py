# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_l2_clip``."""

import functools
import inspect
import math
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import inkling2_l2_clip as op

# Call site -> (threshold, scaled): Inkling2Attention's clip thresholds.
SITES = {
    "queries": (math.sqrt(512), True),
    "relative states": (8.0, True),
    "keys": (math.sqrt(512), False),
}
BF16, FP32 = torch.bfloat16, torch.float32


def _site(model):
    return next(site for site in SITES if model.endswith(site))


def _scale_positional(fn):
    """``fn(x, scale, *, threshold, ...)``: the contract differentiates the
    positional tensors, and the override takes ``scale`` by keyword."""

    @functools.wraps(fn)
    def call(x, scale, *, threshold, **kwargs):
        return fn(x, threshold, scale=scale, **kwargs)

    return call


# (num_tokens, call site, x dtype, scale dtype, heads, width): every call
# site's dims at a few token counts; bf16 scales (FSDP's mixed precision),
# fp32 ones (autocast), and fp32 x (fp32 compute).
CASES = list(
    dict.fromkeys(
        (t, _site(model), BF16, BF16, dims["H"], dims["W"])
        for model, dims in op.MODEL_DIMS.items()
        for t in (256, 129)
    )
) + [
    (256, "queries", BF16, FP32, 48, 128),
    (129, "relative states", BF16, FP32, 24, 16),
    (64, "queries", FP32, FP32, 24, 128),
    (64, "keys", FP32, FP32, 8, 128),
    (2, "relative states", BF16, BF16, 48, 16),
    (2, "keys", BF16, BF16, 8, 128),
]


class TestInkling2L2Clip(OpContract, unittest.TestCase):
    OP = staticmethod(_scale_positional(op.inkling2_l2_clip))
    NATIVE = staticmethod(_scale_positional(op.native_inkling2_l2_clip))
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # scale

    def scalars(self, case):
        return {"threshold": SITES[case[1]][0]}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, _site(model), BF16, BF16, dims["H"], dims["W"])

    def make_inputs(self, case, seed=0):
        num_tokens, site, dtype, scale_dtype, num_heads, width = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.float32)
        # Row norms on both sides of the threshold: some rows are clipped.
        spread_TH1 = 4 * torch.rand(num_tokens, num_heads, 1, **kw)
        x = spread_TH1 * torch.randn(num_tokens, num_heads, width, **kw)
        x[-1, 0] = 0  # a zero row: its norm's gradient is masked
        scale = None
        if SITES[site][1]:
            scale = (1 + 0.3 * torch.randn(num_heads, width, **kw)).to(scale_dtype)
            scale.requires_grad_(True)
        tangent = torch.randn(num_tokens, num_heads, width, **kw).to(dtype)
        return [x.to(dtype).requires_grad_(True), scale], [tangent]

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#11 declares the override point. Before it,
        # torchtitan has no _clip, or one without a scale (the caller scales).
        try:
            from torchtitan.models.inkling2.attention import _clip
        except ImportError:
            return None
        if "scale" not in inspect.signature(_clip).parameters:
            return None
        return _scale_positional(inspect.unwrap(_clip))


if __name__ == "__main__":
    unittest.main()
