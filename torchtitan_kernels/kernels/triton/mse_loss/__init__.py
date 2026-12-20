# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.mse_loss``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.mse_loss import kernels
from torchtitan_kernels.kernels.triton.mse_loss.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """The loss."""
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [primals[0].new_empty((), dtype=torch.float32)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """``pred_BLC``'s gradient."""
    return [kernels.backward(tangents[0], *primals)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


_OP = TritonOp(
    "mse_loss",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    # The target takes no gradient.
    grads=(0, None),
    saved_results=(),  # not the loss
)


def mse_loss(pred_BLC: torch.Tensor, labels_BLC: torch.Tensor) -> torch.Tensor:
    """The summed squared error as native's; raises ``ValueError`` for inputs
    the kernels don't take (``covers``)."""
    if not covers(pred_BLC, labels_BLC):
        raise ValueError(
            "triton mse_loss takes contiguous bf16 pred and labels of one shape "
            "with a multiple of 4 elements from 2048 to 2^29"
        )
    (loss,) = _OP(pred_BLC, labels_BLC.detach())
    return loss
