# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.residual_sum_and_rmsnorm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.residual_sum_and_rmsnorm import kernels
from torchtitan_kernels.kernels.triton.residual_sum_and_rmsnorm.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], eps: float, weight_grad: bool
) -> list[torch.Tensor]:
    """``h_TD`` and ``out_TD``, then each row's rstd for the backward."""
    return list(kernels.forward(*primals, eps=eps))


def _forward_fake(
    primals: list[torch.Tensor], eps: float, weight_grad: bool
) -> list[torch.Tensor]:
    residual_TD = primals[0]
    rstd_T = residual_TD.new_empty(residual_TD.shape[0], dtype=torch.float32)
    return [torch.empty_like(residual_TD), torch.empty_like(residual_TD), rstd_T]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
    weight_grad: bool,
) -> list[torch.Tensor]:
    """The gradient of ``residual_TD`` (which is ``delta_TD``'s too) and of
    ``weight_D``."""
    grad_h_TD, grad_out_TD = (t.contiguous() for t in tangents)
    (weight_D,) = primals
    h_TD, rstd_T = results
    return list(
        kernels.backward(
            grad_out_TD, grad_h_TD, h_TD, weight_D, rstd_T, weight_grad=weight_grad
        )
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
    weight_grad: bool,
) -> list[torch.Tensor]:
    (weight_D,) = primals
    # residual_TD's gradient is laid out as h_TD (kernels.backward).
    return [torch.empty_like(results[0]), torch.empty_like(weight_D)]


_OP = TritonOp(
    "residual_sum_and_rmsnorm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    # residual_TD and delta_TD share one gradient.
    grads=(0, 0, 1),
    # weight_D, h_TD and rstd_T: not residual_TD, delta_TD or out_TD.
    saved_primals=(2,),
    saved_results=(0, 2),
)


def residual_sum_and_rmsnorm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h_TD, out_TD)`` as native's; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    if not covers(residual_TD, delta_TD, weight_D):
        raise ValueError(
            "triton residual_sum_and_rmsnorm takes contiguous bf16 residual and "
            "delta [T, D] with T >= 1 and a contiguous bf16 weight [D], with D a "
            "multiple of 8 up to 16384; got residual "
            f"{residual_TD.dtype} {tuple(residual_TD.shape)}, delta "
            f"{delta_TD.dtype} {tuple(delta_TD.shape)}, weight {weight_D.dtype} "
            f"{tuple(weight_D.shape)}"
        )
    # Native's backward computes the weight's gradient only if the weight
    # requires grad, and rounds the input gradient differently without it
    # (kernels.backward); the backward takes that with the other scalars.
    h_TD, out_TD = _OP(
        residual_TD, delta_TD, weight_D, eps=eps, weight_grad=weight_D.requires_grad
    )
    return h_TD, out_TD
