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
    rstd_T = results[1]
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
)


def muse_spark_input_scaled_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    gain_center: float,
    eps: float,
) -> torch.Tensor:
    """``rms_norm((weight_D + gain_center) * x_TD)``; raises ``ValueError`` for
    inputs the kernels don't take."""
    kernels.check_inputs(x_TD, weight_D)
    if x_TD.shape[0] < 1:
        raise ValueError("triton muse_spark_input_scaled_rmsnorm takes T >= 1")
    # Native's RMSNorm takes another path for an input not 16-byte aligned,
    # which these kernels don't follow.
    if x_TD.storage_offset() % 8:
        raise ValueError(
            "triton muse_spark_input_scaled_rmsnorm takes x 16-byte aligned "
            f"(a storage offset that is a multiple of 8), got {x_TD.storage_offset()}"
        )
    (out_TD,) = _OP(x_TD, weight_D, gain_center=gain_center, eps=eps)
    return out_TD
