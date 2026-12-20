# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.deepseek_v4_compressor_pool``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.deepseek_v4_compressor_pool import kernels
from torchtitan_kernels.kernels.triton.deepseek_v4_compressor_pool.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor],
    norm_eps: float,
    overlap: bool,
    head_dim: int,
) -> list[torch.Tensor]:
    """``out_GD``, then for the backward ``y_GD`` (the norm's bf16 input),
    ``rstd_G``, and without overlap the softmax's ``max_GD`` and ``sum_GD``
    (empty with overlap)."""
    return list(
        kernels.forward(*primals, norm_eps=norm_eps, overlap=overlap, head_dim=head_dim)
    )


def _forward_fake(
    primals: list[torch.Tensor],
    norm_eps: float,
    overlap: bool,
    head_dim: int,
) -> list[torch.Tensor]:
    start_G = primals[4]
    num_slots = start_G.shape[0]
    kw = dict(device=start_G.device, dtype=torch.bfloat16)
    fp32 = dict(device=start_G.device, dtype=torch.float32)
    stats_shape = (0,) if overlap else (num_slots, head_dim)
    return [
        torch.empty(num_slots, head_dim, **kw),
        torch.empty(num_slots, head_dim, **kw),
        torch.empty(num_slots, **fp32),
        torch.empty(stats_shape, **fp32),
        torch.empty(stats_shape, **fp32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    norm_eps: float,
    overlap: bool,
    head_dim: int,
) -> list[torch.Tensor]:
    """``kv_LC``'s, ``score_LC``'s, ``ape_RC``'s and ``norm_weight_D``'s
    gradients."""
    return list(
        kernels.backward(
            tangents[0], *primals, *results, overlap=overlap, head_dim=head_dim
        )
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    norm_eps: float,
    overlap: bool,
    head_dim: int,
) -> list[torch.Tensor]:
    kv_LC, score_LC, ape_RC = primals[:3]
    norm_weight_D = primals[6]
    return [
        torch.empty_like(kv_LC),
        torch.empty_like(score_LC),
        torch.empty_like(ape_RC),
        torch.empty_like(norm_weight_D),
    ]


_OP = TritonOp(
    "deepseek_v4_compressor_pool",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2, None, None, None, 3, None),
    # y_GD, rstd_G and the softmax's max_GD and sum_GD, not the output.
    saved_results=(1, 2, 3, 4),
)


def deepseek_v4_compressor_pool(
    kv_LC: torch.Tensor,
    score_LC: torch.Tensor,
    ape_RC: torch.Tensor,
    positions_L: torch.Tensor,
    start_G: torch.Tensor,
    first_G: torch.Tensor,
    norm_weight_D: torch.Tensor,
    rope_cache_PF: torch.Tensor,
    *,
    norm_eps: float,
    overlap: bool,
    head_dim: int,
    rope_head_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The pooled, normalized and rotated entries ``[G, D]``; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    primals = (
        kv_LC,
        score_LC,
        ape_RC,
        positions_L,
        start_G,
        first_G,
        norm_weight_D,
        rope_cache_PF,
    )
    if not covers(
        *primals,
        overlap=overlap,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        dtype=dtype,
    ):
        raise ValueError(
            "triton deepseek_v4_compressor_pool takes contiguous CUDA inputs: fp32 kv "
            "and score [L, C] and ape [R, C] with R = 4 and overlap (C = 2D) or "
            "R = 128 without (C = D), L >= R, D in (128, 512), int64 positions [L], "
            "int32 start_G and bool first_G [G] with G >= 1, a bf16 norm weight [D], "
            "dtype bf16, rope_head_dim 64 and a complex64 cache [P, 32] without a "
            "gradient"
        )
    (out_GD,) = _OP(*primals, norm_eps=norm_eps, overlap=overlap, head_dim=head_dim)
    return out_GD
