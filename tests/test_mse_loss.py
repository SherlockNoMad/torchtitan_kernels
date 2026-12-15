# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mse_loss``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import mse_loss as op

# Distinct dims (the Flux flavors share theirs).
DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())

# The Flux Dev and Schnell recipes use 32 and 64 images per microbatch,
# respectively. Each 256-pixel image contributes 256 latent patches.
CASES = [
    (b, p, dims) for dims in DIMS for b, p in ((32, 256), (64, 256), (3, 129), (1, 2))
]


class TestMseLoss(OpContract, unittest.TestCase):
    OP = staticmethod(op.mse_loss)
    NATIVE = staticmethod(op.native_mse_loss)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # 256 patches per 256-pixel image.
        return (max(1, num_tokens // 256), 256, dims)

    def make_inputs(self, case, seed=0):
        num_images, num_patches, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        shape = (num_images, num_patches, dims["C"])
        pred_BLC = torch.randn(shape, **kw).requires_grad_(True)
        # The velocity target noise - latents takes no gradient.
        labels_BLC = torch.randn(shape, **kw) - torch.randn(shape, **kw)
        # The summed loss is divided by the step's token count.
        grad_loss = torch.rand((), device="cuda") / (num_images * num_patches)
        return [pred_BLC, labels_BLC], [grad_loss]

    def torchtitan_reference(self):
        from torchtitan.components.loss import mse_loss

        return inspect.unwrap(mse_loss)


if __name__ == "__main__":
    unittest.main()
