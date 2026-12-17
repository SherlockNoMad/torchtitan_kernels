# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.mse_loss import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_mse_loss,
)

REFERENCE = native_mse_loss
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; the
# loss's sum still adds in Inductor's order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# 256 latent patches per 256-pixel image, as the Flux recipes train.
_PATCHES_PER_IMAGE = 256

# The loss sums every element: Inductor splits the sum into 512 ranges of
# consecutive elements, and indexes [B, L, C] by a range's start plus an
# offset modulo the element count. bf16 pins L = 256 (256-pixel images, as the
# Flux recipes train) and C = 64 (every model's), with B symbolic, so each
# range is a whole number of 16-byte vectors: Triton loads 8 elements at a
# time and computes the modulo once per vector. With every dim symbolic
# (bf16_any_shape, for other image sizes) it loads one element at a time, at
# 1.7x torch.compile's time at 256k tokens. The largest model case (1M tokens,
# 64 channels) is 2^26 elements, far from int64 indexing. Each compiles at
# about 64k tokens' elements, where Inductor picks 512 ranges, as
# torch.compile does from 64k to 256k tokens; Flux Dev's microbatch (32
# images) would get 64, which leaves most of the GPU idle from 64k tokens.
SPECIALIZATIONS = {
    "bf16": dict(num_images=256, num_patches=_PATCHES_PER_IMAGE, num_channels=64),
    "bf16_any_shape": dict(num_images=500, num_patches=129, num_channels=64),
}
SPECIALIZATION_STATIC_DIMS = {"bf16": [(0, 1), (0, 2), (1, 1), (1, 2)]}

# Every model's channels at 4k to 256k tokens (16 to 1024 images).
TUNE_CASES = [
    dict(
        num_images=t // _PATCHES_PER_IMAGE,
        num_patches=_PATCHES_PER_IMAGE,
        num_channels=c,
    )
    for c in sorted({d["C"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
]

# Image, patch and channel counts other than the hint, down to 2 x 2 x 2.
VERIFY_CASES = [
    dict(num_images=b, num_patches=p, num_channels=c)
    for b, p, c in [
        (2, 2, 2),
        (3, 129, 64),
        (64, 256, 64),
        (5, 7, 3),
        (2, 256, 64),
        (1000, 256, 64),
    ]
]


def make_primals(
    *, num_images: int, num_patches: int, num_channels: int
) -> list[torch.Tensor]:
    """``pred_BLC`` and ``labels_BLC``: the predicted velocity and the target
    ``noise - latents``, which takes no gradient."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    shape = (num_images, num_patches, num_channels)
    pred_BLC = torch.randn(shape, **kw)
    labels_BLC = torch.randn(shape, **kw) - torch.randn(shape, **kw)
    return [pred_BLC.requires_grad_(True), labels_BLC]
