# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v4_hc_pre_mixes``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import deepseek_v4_hc_pre_mixes as op

# DeepSeek-V4's norm_eps.
NORM_EPS = 1e-6

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 16)]


class TestDeepSeekV4HcPreMixes(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v4_hc_pre_mixes)
    NATIVE = staticmethod(op.native_deepseek_v4_hc_pre_mixes)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # hc_fn

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        m, d = dims["M"], dims["D"]
        f, c = m * d, (2 + m) * m
        torch.manual_seed(seed)
        # HcPre flattens the bf16 branches and casts them to float32; hc_fn is
        # a float32 parameter (trunc_normal_, std 0.02).
        x_TF = torch.randn(num_tokens, f, device="cuda", dtype=torch.bfloat16).float()
        hc_fn_CF = torch.nn.init.trunc_normal_(
            torch.empty(c, f, device="cuda"), std=0.02
        )
        primals = [x_TF.requires_grad_(True), hc_fn_CF.requires_grad_(True)]
        tangent_TC = torch.randn(num_tokens, c, device="cuda")
        return primals, [tangent_TC]

    def scalars(self, case):
        return {"norm_eps": NORM_EPS}

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#10 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.deepseek_v4.mhc import _hc_pre_mixes
        except ImportError:
            return None
        return inspect.unwrap(_hc_pre_mixes)


if __name__ == "__main__":
    unittest.main()
