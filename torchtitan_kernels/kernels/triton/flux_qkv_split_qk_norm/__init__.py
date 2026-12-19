# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.flux_qkv_split_qk_norm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.flux_qkv_split_qk_norm import kernels
from torchtitan_kernels.kernels.triton.flux_qkv_split_qk_norm.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor],
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> list[torch.Tensor]:
    """``q_BLHK``, ``k_BLHK``."""
    return list(
        kernels.forward(
            *primals, num_heads=num_heads, query_eps=query_eps, key_eps=key_eps
        )
    )


def _forward_fake(
    primals: list[torch.Tensor],
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> list[torch.Tensor]:
    qkv = primals[0]
    num_images, seq_len, channels = qkv.shape
    shape = (num_images, seq_len, num_heads, channels // (3 * num_heads))
    return [qkv.new_empty(shape) for _ in range(2)]


def _value(
    primals: list[torch.Tensor],
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> torch.Tensor:
    """``v_BLHV``: native's view of the qkv."""
    return primals[0].unflatten(-1, (3, num_heads, -1))[:, :, 2]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> list[torch.Tensor]:
    """``qkv``'s, ``query_weight_K``'s and ``key_weight_K``'s gradients."""
    # The kernels read any output gradient strides but the channels'.
    tangents = [t if t.stride(-1) == 1 else t.contiguous() for t in tangents]
    return list(
        kernels.backward(
            *tangents,
            *primals,
            num_heads=num_heads,
            query_eps=query_eps,
            key_eps=key_eps,
        )
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> list[torch.Tensor]:
    qkv, query_weight_K, key_weight_K = primals
    return [
        torch.empty(qkv.shape, dtype=qkv.dtype, device=qkv.device),
        torch.empty_like(query_weight_K),
        torch.empty_like(key_weight_K),
    ]


_OP = TritonOp(
    "flux_qkv_split_qk_norm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, 2),
    # The backward reads every input (it recomputes the norms), not q or k.
    saved_results=(),
    view_outputs=(_value,),
)


def flux_qkv_split_qk_norm(
    qkv: torch.Tensor,
    query_weight_K: torch.Tensor,
    key_weight_K: torch.Tensor,
    *,
    num_heads: int,
    query_eps: float | None,
    key_eps: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The q, k and v heads, q and k normed as native does and v a view of
    ``qkv``; raises ``ValueError`` for inputs the kernels don't take
    (``covers``)."""
    if not covers(qkv, query_weight_K, key_weight_K, num_heads=num_heads):
        raise ValueError(
            "triton flux_qkv_split_qk_norm takes bf16 qkv [B, L, 3 * H * 128] "
            "with unit channel stride and 1 to 2^31 - 1 tokens, and contiguous "
            "bf16 weights [128]"
        )
    q_BLHK, k_BLHK, v_BLHV = _OP(
        qkv,
        query_weight_K,
        key_weight_K,
        num_heads=num_heads,
        query_eps=query_eps,
        key_eps=key_eps,
    )
    return q_BLHK, k_BLHK, v_BLHV
