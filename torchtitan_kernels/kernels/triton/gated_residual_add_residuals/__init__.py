# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.gated_residual_add_residuals``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.gated_residual_add_residuals import kernels
from torchtitan_kernels.kernels.triton.gated_residual_add_residuals.kernels import (
    covers,
)
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.empty_like(primals[1])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of the update and the write gates; the residual's is the
    tangent itself (``grads``)."""
    update_TD, write_TS = primals
    return list(kernels.backward(tangents[0].contiguous(), update_TD, write_TS))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "gated_residual_add_residuals",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, ("tangent", 0), 1),
    # The backward reads the update and the write gates, not the residual or
    # the output.
    saved_primals=(0, 2),
    saved_results=(),
)


def gated_residual_add_residuals(
    update_TD: torch.Tensor, residual_TC: torch.Tensor, write_TS: torch.Tensor
) -> torch.Tensor:
    """``residual_TC + update_TD * write_TS`` per stream, as native's; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(update_TD, residual_TC, write_TS):
        raise ValueError(
            "triton gated_residual_add_residuals takes contiguous bf16 update "
            "[T, D], residual [T, 4 * D] and write gates [T, 4] with T >= 1 "
            "and D a multiple of 8 from 256 to 4096"
        )
    (out_TC,) = _OP(update_TD, residual_TC, write_TS)
    return out_TC
