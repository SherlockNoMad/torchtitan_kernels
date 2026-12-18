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

# strict_pointwise makes Inductor round and compute as CUDA eager does.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# The loss's sum runs as ATen's sum, as native's does (mse_loss sums the
# squared errors with at::sum_out): Inductor writes the fp32 squared errors in
# one elementwise kernel and the wrapper sums them with aten.sum, which adds
# in native's order at every size. No Triton reduction Inductor generates adds
# in that order: ATen's full reduction picks its blocks and its number of CTAs
# from the element count and the SM count.
ATEN_REDUCTIONS = (torch.ops.aten.sum.default,)

# 256 latent patches per 256-pixel image, as the Flux recipes train.
_PATCHES_PER_IMAGE = 256

# The kernel is elementwise, so one specialization with every dim symbolic
# runs every image size at full width (Triton vectorizes the loads when the
# element count is a multiple of 16, as every model's is). A rank batch of one
# image gets its own, with B static: Inductor compiles a symbolic size as at
# least 2. The largest model case (1M tokens, 64 channels) is 2^26 elements,
# far from int64 indexing.
SPECIALIZATIONS = {
    "bf16": dict(num_images=64, num_patches=_PATCHES_PER_IMAGE, num_channels=64),
    "bf16_one_image": dict(
        num_images=1, num_patches=_PATCHES_PER_IMAGE, num_channels=64
    ),
}
SPECIALIZATION_STATIC_DIMS = {"bf16_one_image": [(0, 0), (1, 0)]}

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

# Image, patch and channel counts other than the hint, down to 1 x 2 x 2.
VERIFY_CASES = [
    dict(num_images=b, num_patches=p, num_channels=c)
    for b, p, c in [
        (2, 2, 2),
        (1, 2, 2),
        (1, 256, 64),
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
