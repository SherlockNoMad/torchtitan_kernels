# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.mxfp8_linear_quantize_1x32``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.custom_ops import define_op, plain_eager
from torchtitan_kernels.kernels.triton.mxfp8_linear_quantize_1x32 import kernels
from torchtitan_kernels.kernels.triton.mxfp8_linear_quantize_1x32.kernels import (
    covers,
)


def _cast(
    x_MK: torch.Tensor, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return kernels.cast(x_MK, rowwise, colwise)


def _cast_fake(
    x_MK: torch.Tensor, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return kernels.cast_outputs(x_MK, rowwise, colwise)


# Forward only: the op runs with autograd off and has no gradient.
_OP = define_op(
    "torchtitan_kernels_triton", "mxfp8_linear_quantize_1x32", _cast, _cast_fake
)


def mxfp8_linear_quantize_1x32(
    x_MK: torch.Tensor, *, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(qdata_row_MK, qdata_col_MK, scale_row, scale_col)``; raises
    ``ValueError`` for inputs the kernel doesn't take (``covers``)."""
    if not covers(x_MK, rowwise, colwise):
        raise ValueError(
            "triton mxfp8_linear_quantize_1x32 takes a bf16 CUDA x [M, K] with "
            "M >= 1 and K a positive multiple of 32, and rowwise, colwise or both"
        )
    if plain_eager([x_MK]):  # skip the custom op's dispatch
        return _cast(x_MK, rowwise, colwise)
    return _OP(x_MK, rowwise, colwise)
