# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.muse_spark_attention_qk``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.muse_spark_attention_qk import kernels
from torchtitan_kernels.kernels.triton.muse_spark_attention_qk.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _unpack(
    primals: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # qkv_TC, then positions_T when the layer reads them, then the RoPE cache
    qkv_TC, positions_T, cache_PF = [*primals, None, None][:3]
    return qkv_TC, positions_T, cache_PF


def _forward(
    primals: list[torch.Tensor],
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
) -> list[torch.Tensor]:
    """``query_TNH``, ``key_TKH``, ``value_TKH``."""
    return list(
        kernels.forward(
            *_unpack(primals),
            heads_per_kv=heads_per_kv,
            head_dim=head_dim,
            norm_eps=norm_eps,
            scale_query_by=scale_query_by,
            position_temperature_floor_scale=position_temperature_floor_scale,
            position_temperature_query_scale=position_temperature_query_scale,
        )
    )


def _forward_fake(
    primals: list[torch.Tensor],
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
) -> list[torch.Tensor]:
    qkv_TC = primals[0]
    num_tokens, channels = qkv_TC.shape
    num_kv_heads = channels // ((heads_per_kv + 2) * head_dim)
    return [
        qkv_TC.new_empty(num_tokens, num_kv_heads * heads_per_kv, head_dim),
        qkv_TC.new_empty(num_tokens, num_kv_heads, head_dim),
        qkv_TC.new_empty(num_tokens, num_kv_heads, head_dim),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
) -> list[torch.Tensor]:
    """``qkv_TC``'s gradient."""
    return [
        kernels.backward(
            *(t.contiguous() for t in tangents),
            *_unpack(primals),
            heads_per_kv=heads_per_kv,
            head_dim=head_dim,
            norm_eps=norm_eps,
            scale_query_by=scale_query_by,
            position_temperature_floor_scale=position_temperature_floor_scale,
            position_temperature_query_scale=position_temperature_query_scale,
        )
    ]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
) -> list[torch.Tensor]:
    qkv_TC = primals[0]
    return [torch.empty(qkv_TC.shape, dtype=qkv_TC.dtype, device=qkv_TC.device)]


# One op per primal count: (qkv_TC,) on a global layer without temperature,
# (qkv_TC, positions_T) with temperature, (qkv_TC, positions_T, cache_PF) with
# RoPE. Only qkv_TC takes a gradient.
_OPS = {
    num_primals: TritonOp(
        f"muse_spark_attention_qk_{num_primals}",
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=3,
        grads=(0,) + (None,) * (num_primals - 1),
        saved_results=(),  # not the query, key or value
    )
    for num_primals in (1, 2, 3)
}


def muse_spark_attention_qk(
    qkv_TC: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor | None,
    *,
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The query, key and value heads, normed, scaled and rotated as native
    does; raises ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(
        qkv_TC, positions_T, cache_PF, heads_per_kv=heads_per_kv, head_dim=head_dim
    ):
        raise ValueError(
            "triton muse_spark_attention_qk takes bf16 qkv_TC [T, C] with T >= 1 "
            "and contiguous rows, head_dim a multiple of 8, contiguous int64 "
            "positions_T, and a contiguous complex64 cache_PF without a gradient"
        )
    temperature = (
        position_temperature_floor_scale is not None
        and position_temperature_query_scale is not None
    )
    if temperature and positions_T is None:
        raise ValueError("positions are required for attention temperature tuning")
    if cache_PF is not None and positions_T is None:
        # Native's cache_PF[:T].
        positions_T = torch.arange(qkv_TC.shape[0], device=qkv_TC.device)
    primals = [qkv_TC]
    if temperature or cache_PF is not None:
        primals.append(positions_T)
    if cache_PF is not None:
        primals.append(cache_PF)
    query_TNH, key_TKH, value_TKH = _OPS[len(primals)](
        *primals,
        heads_per_kv=heads_per_kv,
        head_dim=head_dim,
        norm_eps=norm_eps,
        scale_query_by=scale_query_by,
        position_temperature_floor_scale=position_temperature_floor_scale,
        position_temperature_query_scale=position_temperature_query_scale,
    )
    return query_TNH, key_TKH, value_TKH
