# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.inkling2_rms_norm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.inkling2_rms_norm import kernels
from torchtitan_kernels.kernels.triton.inkling2_rms_norm.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """``out_TD``, then ``rstd_T`` (fp32, one per row) for the backward.
    ``primals`` are ``x_TD``, for an fp32 ``x_TD`` a view of it, and
    ``weight_D`` (see ``_SPLIT_OP``)."""
    return list(kernels.forward(primals[0], primals[-1], eps=eps))


def _forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    x_TD = primals[0]
    return [
        torch.empty(x_TD.shape, dtype=x_TD.dtype, device=x_TD.device),
        x_TD.new_empty(x_TD.shape[0], dtype=torch.float32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    """``x_TD``'s gradient (an fp32 ``x_TD``'s as native's two terms, the
    product's and then the square's), then ``weight_D``'s in fp32, as native's
    mul hands it to autograd, which casts it to the weight's gradient dtype
    (FSDP2's mixed precision sets an fp32 ``grad_dtype`` on bf16
    parameters)."""
    x_TD, weight_D = primals
    grad_TD = tangents[0].contiguous()
    return list(kernels.backward(grad_TD, x_TD, weight_D, results[0]))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    x_TD, weight_D = primals
    num_x_terms = 2 if x_TD.dtype == torch.float32 else 1
    return [
        *(
            torch.empty(x_TD.shape, dtype=x_TD.dtype, device=x_TD.device)
            for _ in range(num_x_terms)
        ),
        torch.empty_like(weight_D, dtype=torch.float32),
    ]


# A bf16 x_TD: native's cast adds its gradient's two terms in fp32, so the
# op hands autograd one gradient.
_OP = TritonOp(
    "inkling2_rms_norm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    saved_results=(1,),  # not out_TD
)

# An fp32 x_TD is native's xf itself, read twice, by the square and then by
# the product, so autograd gets its gradient as two terms, the product's
# first, and adds each to what x_TD's other uses passed before; one summed
# gradient would round differently. So x_TD is a primal twice, the second
# time as a view (torch.compile doesn't trace one tensor passed twice): the
# backward's first term reaches x_TD, and its second, through the view's
# node, comes next, as native's do.
_SPLIT_OP = TritonOp(
    "inkling2_rms_norm_split",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2),
    saved_primals=(0, 2),  # x_TD and weight_D, not the view
    saved_results=(1,),  # not out_TD
)


def inkling2_rms_norm(
    x_TD: torch.Tensor, weight_D: torch.Tensor, eps: float
) -> torch.Tensor:
    """``(weight_D * x_TD * rsqrt(mean(x_TD^2, -1) + eps))`` in fp32, cast to
    ``x_TD``'s dtype; raises ``ValueError`` for inputs the kernels don't take
    (``covers``)."""
    if not covers(x_TD, weight_D):
        raise ValueError(
            "triton inkling2_rms_norm takes an fp32 or bf16 x [T, D] with unit "
            "stride over D, D a multiple of 4 from 128 to 16384 (below 16 rows, "
            "up to where ATen splits a row across warps), and a contiguous fp32 "
            f"or bf16 weight [D]; got x {x_TD.dtype}{list(x_TD.shape)} stride "
            f"{x_TD.stride()}, weight {weight_D.dtype}{list(weight_D.shape)}"
        )
    if x_TD.dtype == torch.float32:
        (out_TD,) = _SPLIT_OP(x_TD, x_TD.view_as(x_TD), weight_D, eps=eps)
    else:
        (out_TD,) = _OP(x_TD, weight_D, eps=eps)
    return out_TD
