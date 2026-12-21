# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_rms_norm``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import inkling2_rms_norm as op

# Every Inkling2RMSNorm in torchtitan's flavors.
EPS = 1e-6

# (num_tokens, use, weight dtype): every use's dims and layout at a few token
# counts with the bf16 weight FSDP's mixed precision hands over, and the fp32
# inputs with an fp32 weight (autocast instead).
CASES = [(t, use, torch.bfloat16) for use in op.MODEL_DIMS for t in (256, 129, 2)] + [
    (256, use, torch.float32) for use in op.MODEL_DIMS if "embeddings" not in use
]


class TestInkling2RMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_rms_norm)
    NATIVE = staticmethod(op.native_inkling2_rms_norm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, torch.bfloat16)

    def make_inputs(self, case, seed=0):
        num_tokens, use, weight_dtype = case
        dim = op.MODEL_DIMS[use]["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda")
        if use.endswith("embeddings"):
            x_TD = torch.randn(num_tokens, dim, dtype=torch.bfloat16, **kw)
        elif use.endswith("full-attention q/k/v"):
            # The key of a full-attention layer's [T, 3, D] block mix.
            x_T3D = 2 * torch.randn(num_tokens, 3, dim, dtype=torch.float32, **kw)
            x_TD = x_T3D[:, 1]
        else:
            x_TD = 2 * torch.randn(num_tokens, dim, dtype=torch.float32, **kw)
        x_TD.requires_grad_(True)
        weight_D = (1 + 0.1 * torch.randn(dim, **kw)).to(weight_dtype)
        weight_D.requires_grad_(True)
        tangent_TD = torch.randn(num_tokens, dim, **kw).to(x_TD.dtype)
        return [x_TD, weight_D], [tangent_TD]

    def scalars(self, case):
        return {"eps": EPS}

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#12 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.inkling2.model import _rms_norm
        except ImportError:
            return None
        return inspect.unwrap(_rms_norm)


if __name__ == "__main__":
    unittest.main()
