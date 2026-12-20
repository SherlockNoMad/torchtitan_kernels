# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.muse_spark_input_scaled_rmsnorm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.muse_spark_input_scaled_rmsnorm import kernels
from torchtitan_kernels.kernels.triton.muse_spark_input_scaled_rmsnorm.kernels import (
    covers,
)
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], gain_center: float, eps: float
) -> list[torch.Tensor]:
    """``out_TD``, then ``rstd_T`` (fp32) for the backward."""
    x_TD, weight_D = primals
    return list(kernels.forward(x_TD, weight_D, gain_center=gain_center, eps=eps))


def _forward_fake(
    primals: list[torch.Tensor], gain_center: float, eps: float
) -> list[torch.Tensor]:
    x_TD = primals[0]
    return [torch.empty_like(x_TD), x_TD.new_empty(x_TD.shape[0], dtype=torch.float32)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    gain_center: float,
    eps: float,
) -> list[torch.Tensor]:
    """``x_TD``'s and ``weight_D``'s gradients."""
    x_TD, weight_D = primals
    (rstd_T,) = results
    grad_TD = tangents[0].contiguous()
    return list(
        kernels.backward(grad_TD, x_TD, weight_D, rstd_T, gain_center=gain_center)
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    gain_center: float,
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "muse_spark_input_scaled_rmsnorm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    saved_results=(1,),  # not out_TD
)


def muse_spark_input_scaled_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    gain_center: float,
    eps: float,
) -> torch.Tensor:
    """``rms_norm((weight_D + gain_center) * x_TD)``; raises ``ValueError`` for
    inputs the kernels don't take (``covers``)."""
    if not covers(x_TD, weight_D):
        raise ValueError(
            "triton muse_spark_input_scaled_rmsnorm takes contiguous bf16 x [T, D], "
            "16-byte aligned, and weight [D], with D a multiple of 8 up to 16384"
        )
    (out_TD,) = _OP(x_TD, weight_D, gain_center=gain_center, eps=eps)
    return out_TD
