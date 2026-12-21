# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.moe_weighted_gather_sum``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.moe_weighted_gather_sum import kernels
from torchtitan_kernels.kernels.triton.moe_weighted_gather_sum.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    routed_output_ND, topk_scores_TK, _ = primals
    return [
        routed_output_ND.new_empty(topk_scores_TK.shape[0], routed_output_ND.shape[1])
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``routed_output_ND`` and ``topk_scores_TK``."""
    (grad_TD,) = tangents
    # Native's bits don't depend on the gradient's layout (checked:
    # transposed, column-sliced, row-strided and expanded gradients).
    return list(kernels.backward(grad_TD.contiguous(), *primals))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0]), torch.empty_like(primals[1])]


_OP = TritonOp(
    "moe_weighted_gather_sum",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, None),  # row_of_route_N takes no gradient
    # The backward reads the primals alone: out_TD doesn't stay alive for it.
    saved_results=(),
)


def moe_weighted_gather_sum(
    routed_output_ND: torch.Tensor,
    *,
    topk_scores_TK: torch.Tensor,
    row_of_route_N: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """``out_TD`` as native's; raises ``ValueError`` for inputs the kernels
    don't take (``covers``)."""
    if not covers(routed_output_ND, topk_scores_TK, row_of_route_N, output_dtype):
        raise ValueError(
            "triton moe_weighted_gather_sum takes contiguous bf16 or fp32 "
            "routed_output_ND [N, D] with output_dtype its dtype, contiguous fp32 "
            "topk_scores_TK [T, K] with N = T * K >= 16, and contiguous int64 "
            "row_of_route_N [N], with D a multiple of 4 from 128 to 16384; use "
            'backend="native" for other inputs'
        )
    (out_TD,) = _OP(routed_output_ND, topk_scores_TK, row_of_route_N)
    return out_TD
