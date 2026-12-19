# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.layer_norm``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import layer_norm as op


def _site(dims):
    return (
        dims["D"],
        dims["eps"],
        dims["affine"],
        dims.get("group", 1),
        dims.get("text_L", 0),
    )


# (rows, D, eps, affine, group, text_L): every call site at a few row counts
# (multiples of the group).
CASES = [
    (rows * site[3], *site)
    for site in dict.fromkeys(_site(dims) for dims in op.MODEL_DIMS.values())
    for rows in (4, 3, 1)
] + [(t, *_site(op.MODEL_DIMS["Qwen3.5 0.8B vision"])) for t in (256, 129, 2)]


class TestLayerNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.layer_norm)
    NATIVE = staticmethod(op.native_layer_norm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1, 2)  # weight, bias

    def model_case(self, model, dims, num_tokens):
        group = dims.get("group", 1)
        return (max(1, num_tokens // group) * group, *_site(dims))

    def make_inputs(self, case, seed=0):
        rows, dim, _, affine, group, text_len = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        if group == 1:
            x = torch.randn(rows, dim, **kw)
        else:
            # Flux's last layer normalizes the image slice of its joint
            # stream.
            joint = torch.randn(rows // group, text_len + group, dim, **kw)
            x = joint[:, text_len:]
        weight = bias = None
        if affine:
            # FSDP mixed precision hands the fp32 parameters to forward in bf16.
            weight = (1 + 0.1 * torch.randn(dim, **kw)).requires_grad_(True)
            bias = (0.1 * torch.randn(dim, **kw)).requires_grad_(True)
        return [x.requires_grad_(True), weight, bias], [torch.randn(x.shape, **kw)]

    def scalars(self, case):
        return {"normalized_shape": (case[1],), "eps": case[2]}

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#33 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.common.nn_modules import _layer_norm
        except ImportError:
            return None
        return inspect.unwrap(_layer_norm)


if __name__ == "__main__":
    unittest.main()
