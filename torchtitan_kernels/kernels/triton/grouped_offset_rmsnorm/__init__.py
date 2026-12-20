# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.grouped_offset_rmsnorm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.grouped_offset_rmsnorm import kernels
from torchtitan_kernels.kernels.triton.grouped_offset_rmsnorm.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], group_size: int, eps: float
) -> list[torch.Tensor]:
    """``out_TC``, then each group's ``rstd`` (fp32, ``[T * S]``) for the backward."""
    x_TC, weight_C = primals
    return list(kernels.forward(x_TC, weight_C, group_size=group_size, eps=eps))


def _forward_fake(
    primals: list[torch.Tensor], group_size: int, eps: float
) -> list[torch.Tensor]:
    x_TC = primals[0]
    num_groups = x_TC.shape[0] * (x_TC.shape[1] // group_size)
    return [torch.empty_like(x_TC), x_TC.new_empty(num_groups, dtype=torch.float32)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    group_size: int,
    eps: float,
) -> list[torch.Tensor]:
    """``x_TC``'s and ``weight_C``'s gradients."""
    x_TC, weight_C = primals
    (rstd,) = results
    grad_TC = tangents[0].contiguous()
    return list(kernels.backward(grad_TC, x_TC, weight_C, rstd, group_size=group_size))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    group_size: int,
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "grouped_offset_rmsnorm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    saved_results=(1,),  # not out_TC
)


def grouped_offset_rmsnorm(
    x_TC: torch.Tensor,
    weight_C: torch.Tensor,
    *,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """``rms_norm(x_TSD).flatten(-2) * (1 + weight_C)``; raises ``ValueError``
    for inputs the kernels don't take (``covers``)."""
    if not covers(x_TC, weight_C, group_size):
        raise ValueError(
            "triton grouped_offset_rmsnorm takes contiguous bf16 x [T, C] with "
            "T >= 1 and weight [C], C a multiple of group_size, and group_size "
            "a multiple of 4 below 12288"
        )
    (out_TC,) = _OP(x_TC, weight_C, group_size=group_size, eps=eps)
    return out_TC
