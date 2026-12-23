# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.offset_rmsnorm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.offset_rmsnorm import kernels
from torchtitan_kernels.kernels.triton.offset_rmsnorm.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], eps: float, save_rstd: bool
) -> list[torch.Tensor]:
    """``out_TD``, then ``rstd_R`` (fp32, one per row) for the backward if
    ``save_rstd`` (else ``out_TD`` alone)."""
    x_TD, weight_D = primals
    out_TD, rstd_R = kernels.forward(x_TD, weight_D, eps=eps, save_rstd=save_rstd)
    return [out_TD, rstd_R] if save_rstd else [out_TD]


def _forward_fake(
    primals: list[torch.Tensor], eps: float, save_rstd: bool
) -> list[torch.Tensor]:
    x_TD = primals[0]
    results = [torch.empty(x_TD.shape, dtype=x_TD.dtype, device=x_TD.device)]
    if save_rstd:
        num_rows = x_TD.numel() // x_TD.shape[-1]
        results.append(x_TD.new_empty(num_rows, dtype=torch.float32))
    return results


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
    save_rstd: bool,
) -> list[torch.Tensor]:
    """``x_TD``'s and ``weight_D``'s gradients."""
    x_TD, weight_D = primals
    grad_TD = tangents[0].contiguous()
    return list(kernels.backward(grad_TD, x_TD, weight_D, results[0]))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
    save_rstd: bool,
) -> list[torch.Tensor]:
    x_TD, weight_D = primals
    return [
        torch.empty(x_TD.shape, dtype=x_TD.dtype, device=x_TD.device),
        torch.empty_like(weight_D),
    ]


_OP = TritonOp(
    "offset_rmsnorm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    saved_results=(1,),  # not out_TD
)


def offset_rmsnorm(
    x_TD: torch.Tensor, weight_D: torch.Tensor, *, eps: float
) -> torch.Tensor:
    """``(1 + weight_D) * x_TD * rsqrt(mean(x_TD^2, -1) + eps)``; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(x_TD, weight_D):
        raise ValueError(
            "triton offset_rmsnorm takes a bf16 x [T, D] or [T, H, D] with unit "
            "stride over D, contiguous or not dense, at least 16 rows, D a "
            "multiple of 4 from 128 to 16384, and a contiguous bf16 or fp32 "
            "weight [D]"
        )
    # rstd only feeds the backward: a call autograd won't record (an RL
    # generator's, under inference mode) doesn't write or return it. The
    # backward takes save_rstd with the other scalars; it's True whenever one
    # runs.
    save_rstd = torch.is_grad_enabled() and (
        x_TD.requires_grad or weight_D.requires_grad
    )
    (out_TD,) = _OP(x_TD, weight_D, eps=eps, save_rstd=save_rstd)
    return out_TD
