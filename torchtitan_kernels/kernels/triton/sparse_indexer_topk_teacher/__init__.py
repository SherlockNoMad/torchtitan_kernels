# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.sparse_indexer_topk_teacher``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp
from torchtitan_kernels.kernels.triton.sparse_indexer_topk_teacher import kernels
from torchtitan_kernels.kernels.triton.sparse_indexer_topk_teacher.kernels import (
    covers,
)


def _forward(
    primals: list[torch.Tensor], softmax_scale: float, num_heads: int, chunk_size: int
) -> list[torch.Tensor]:
    return [
        kernels.forward(
            *primals,
            softmax_scale=softmax_scale,
            num_heads=num_heads,
            chunk_size=chunk_size,
        )
    ]


def _forward_fake(
    primals: list[torch.Tensor], softmax_scale: float, num_heads: int, chunk_size: int
) -> list[torch.Tensor]:
    q_THD, _, gather_TK, _, _ = primals
    return [q_THD.new_empty((q_THD.shape[0], gather_TK.shape[1]), dtype=torch.float32)]


# No gradient: covers() takes no input that requires one.
def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    softmax_scale: float,
    num_heads: int,
    chunk_size: int,
) -> list[torch.Tensor]:
    return []


# The whole teacher (the gathers, native's bmm calls and the chunk kernels) as
# one custom op: torch.compile sees its output only.
_OP = TritonOp(
    "sparse_indexer_topk_teacher",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward,
    num_outputs=1,
    grads=(None, None, None, None, None),
)


def sparse_indexer_topk_teacher(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    gather_TK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    *,
    softmax_scale: float,
    num_heads: int,
    chunk_size: int,
) -> torch.Tensor:
    """The teacher ``[T, K]`` fp32; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    if not covers(
        q_THD,
        cmp_k_SD,
        topk_indices_TK,
        gather_TK,
        attn_lse_TH,
        padding_mask_T,
        num_heads=num_heads,
        chunk_size=chunk_size,
    ):
        raise ValueError(kernels.COVERED)
    # Native's masks, for every token at once (the same bits per chunk).
    valid_TK = topk_indices_TK >= 0
    if padding_mask_T is not None:
        valid_TK = valid_TK & ~padding_mask_T[:, None]
    (p_TK,) = _OP(
        q_THD,
        cmp_k_SD,
        gather_TK,
        attn_lse_TH,
        valid_TK,
        softmax_scale=float(softmax_scale),
        num_heads=int(num_heads),
        chunk_size=int(chunk_size),
    )
    return p_TK
