# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.fp32_to_bf16_split``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.custom_ops import define_op, plain_eager
from torchtitan_kernels.kernels.triton.fp32_to_bf16_split import kernels


def _split(x_TO: torch.Tensor, num_pieces: int, dim: int) -> torch.Tensor:
    return kernels.split(x_TO, num_pieces, dim)


def _split_fake(x_TO: torch.Tensor, num_pieces: int, dim: int) -> torch.Tensor:
    return kernels.split_outputs(x_TO, num_pieces, dim)


# Forward only: the op runs in HiMidLoLinear's backward, on a tensor that
# takes no gradient.
_OP = define_op("torchtitan_kernels_triton", "fp32_to_bf16_split", _split, _split_fake)


def fp32_to_bf16_split(x_TO: torch.Tensor, num_pieces: int, dim: int) -> torch.Tensor:
    """The pieces, concatenated along ``dim``; raises ``ValueError`` for
    inputs the kernel doesn't take (``kernels.covers``) and for an ``x_TO``
    that requires grad (with grad enabled), whose gradient would be lost."""
    if not kernels.covers(x_TO, num_pieces, dim):
        what = (
            f"{x_TO.dtype} {tuple(x_TO.shape)} stride {x_TO.stride()} on {x_TO.device}"
            if isinstance(x_TO, torch.Tensor)
            else type(x_TO).__name__
        )
        raise ValueError(
            "fp32_to_bf16_split (triton) takes a contiguous fp32 CUDA x_TO "
            f"[T, O], num_pieces 2 or 3 and dim 0 or 1; got x_TO {what}, "
            f"num_pieces {num_pieces!r}, dim {dim!r}."
        )
    if torch.is_grad_enabled() and x_TO.requires_grad:
        raise ValueError(
            "fp32_to_bf16_split (triton) has no gradient; got an x_TO that "
            "requires grad."
        )
    if plain_eager([x_TO]):  # skip the custom op's dispatch
        return _split(x_TO, num_pieces, dim)
    return _OP(x_TO, num_pieces, dim)
