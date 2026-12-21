# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.muse_spark_rmsnorm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.muse_spark_rmsnorm import kernels
from torchtitan_kernels.kernels.triton.muse_spark_rmsnorm.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], gain_center: float, eps: float
) -> list[torch.Tensor]:
    """``out_TD``, then ``rstd_T`` (fp32) and the effective weight ``w_D`` (x's
    dtype) for the backward."""
    x_TD, weight_D = primals
    return list(kernels.forward(x_TD, weight_D, gain_center=gain_center, eps=eps))


def _forward_unweighted(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    (x_TD,) = primals
    return list(kernels.forward(x_TD, None, gain_center=0.0, eps=eps))


def _results_fake(x_TD: torch.Tensor) -> list[torch.Tensor]:
    return [torch.empty_like(x_TD), x_TD.new_empty(x_TD.shape[0], dtype=torch.float32)]


def _forward_fake(
    primals: list[torch.Tensor], gain_center: float, eps: float
) -> list[torch.Tensor]:
    x_TD = primals[0]
    return [*_results_fake(x_TD), x_TD.new_empty(x_TD.shape[1])]


def _forward_unweighted_fake(
    primals: list[torch.Tensor], eps: float
) -> list[torch.Tensor]:
    return _results_fake(primals[0])


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    gain_center: float,
    eps: float,
) -> list[torch.Tensor]:
    """``x_TD``'s and ``weight_D``'s gradients."""
    x_TD, weight_D = primals
    rstd_T, w_D = results
    grad_TD = tangents[0].contiguous()
    return list(kernels.backward(grad_TD, x_TD, rstd_T, weight_D, w_D))


def _backward_unweighted(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    """``x_TD``'s gradient."""
    (x_TD,) = primals
    (rstd_T,) = results
    grad_TD = tangents[0].contiguous()
    return list(kernels.backward(grad_TD, x_TD, rstd_T))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    gain_center: float,
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


def _backward_unweighted_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


_OP = TritonOp(
    "muse_spark_rmsnorm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    saved_results=(1, 2),  # not out_TD
)
_OP_UNWEIGHTED = TritonOp(
    "muse_spark_rmsnorm_unweighted",
    forward=_forward_unweighted,
    forward_fake=_forward_unweighted_fake,
    backward=_backward_unweighted,
    backward_fake=_backward_unweighted_fake,
    num_outputs=1,
    grads=(0,),
    saved_results=(1,),  # not out_TD
)


def muse_spark_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor | None,
    *,
    gain_center: float,
    eps: float,
) -> torch.Tensor:
    """``rms_norm(x_TD, (weight_D + gain_center).to(x_TD.dtype))``; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(x_TD, weight_D):
        raise ValueError(
            "triton muse_spark_rmsnorm takes contiguous bf16 or fp32 x [T, D], "
            "T >= 1, 16-byte aligned, D a multiple of 16 bytes from 4096 bf16 or "
            "2048 fp32 elements to 32 KiB rows, and no weight or a contiguous bf16 "
            "or fp32 weight [D]"
        )
    if weight_D is None:
        (out_TD,) = _OP_UNWEIGHTED(x_TD, eps=eps)
    else:
        (out_TD,) = _OP(x_TD, weight_D, gain_center=gain_center, eps=eps)
    return out_TD
