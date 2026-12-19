# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.moe_sort_routes_by_expert``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.moe_sort_routes_by_expert import kernels
from torchtitan_kernels.kernels.triton.moe_sort_routes_by_expert.kernels import (
    covers,
)
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], expert_ids_sort_dtype: torch.dtype
) -> list[torch.Tensor]:
    """``routed_input_ND`` and ``row_of_route_N`` (also the backward's)."""
    x_TD, topk_expert_ids_TK = primals
    return list(kernels.forward(x_TD, topk_expert_ids_TK, expert_ids_sort_dtype))


def _forward_fake(
    primals: list[torch.Tensor], expert_ids_sort_dtype: torch.dtype
) -> list[torch.Tensor]:
    x_TD, topk_expert_ids_TK = primals
    n = topk_expert_ids_TK.numel()
    return [
        x_TD.new_empty(n, x_TD.shape[1]),
        topk_expert_ids_TK.new_empty(n),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    expert_ids_sort_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """``x_TD``'s gradient, from ``routed_input_ND``'s tangent."""
    return [kernels.backward(tangents[0], results[1], primals[0])]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    expert_ids_sort_dtype: torch.dtype,
) -> list[torch.Tensor]:
    x_TD = primals[0]
    return [x_TD.new_empty(x_TD.shape)]


_OP = TritonOp(
    "moe_sort_routes_by_expert",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, None),
    tangents=(0,),  # row_of_route_N takes no gradient
)


def moe_sort_routes_by_expert(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    *,
    expert_ids_sort_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(routed_input_ND, row_of_route_N)``; raises ``ValueError`` for inputs
    the kernels don't take (``covers``)."""
    if not covers(x_TD, topk_expert_ids_TK, expert_ids_sort_dtype):
        raise ValueError(
            "triton moe_sort_routes_by_expert takes CUDA bf16, fp16 or fp32 x "
            "[T, D] with D >= 2 and contiguous rows, contiguous int64 ids [T, K] with "
            f"1 <= K <= {kernels.MAX_TOP_K} on the same device, and an integer "
            f"sort dtype in {kernels.SORT_DTYPES}"
        )
    routed_input_ND, row_of_route_N = _OP(
        x_TD, topk_expert_ids_TK, expert_ids_sort_dtype=expert_ids_sort_dtype
    )
    return routed_input_ND, row_of_route_N
