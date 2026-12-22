# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.qsa_selected_block_scores``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.qsa_selected_block_scores import kernels
from torchtitan_kernels.kernels.triton.qsa_selected_block_scores.kernels import (
    covers,
    covers_fused,
)
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], scale: float) -> list[torch.Tensor]:
    """The selected blocks' scores, then ``keep_QHB`` (int8) for the
    backward."""
    return list(kernels.forward(*primals, scale=scale))


def _forward_fake(primals: list[torch.Tensor], scale: float) -> list[torch.Tensor]:
    scores_QHG, blocks_QB = primals
    num_queries, num_heads, _ = scores_QHG.shape
    return [
        scores_QHG.new_empty(blocks_QB.shape),
        scores_QHG.new_empty(
            (num_queries, num_heads, blocks_QB.shape[1]), dtype=torch.int8
        ),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    scale: float,
) -> list[torch.Tensor]:
    """``scores_QHG``'s gradient."""
    scores_QHG, blocks_QB = primals
    return [
        kernels.backward(
            tangents[0],
            blocks_QB,
            results[0],
            num_candidates=scores_QHG.shape[2],
            scale=scale,
        )
    ]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    scale: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


# The ops after native's einsum (inputs covers_fused doesn't take): its scores
# in, the selected scores out.
_OP = TritonOp(
    "qsa_selected_block_scores",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, None),
    saved_results=(1,),  # not scores_QB
)


def _fused_forward(primals: list[torch.Tensor], scale: float) -> list[torch.Tensor]:
    """The selected blocks' scores from the query and key, then
    ``keep_QHB``."""
    return list(kernels.fused_forward(*primals, scale=scale))


def _fused_forward_fake(
    primals: list[torch.Tensor], scale: float
) -> list[torch.Tensor]:
    query_QHK, _, blocks_QB = primals
    num_queries, num_heads, _ = query_QHK.shape
    return [
        query_QHK.new_empty(blocks_QB.shape),
        query_QHK.new_empty(
            (num_queries, num_heads, blocks_QB.shape[1]), dtype=torch.int8
        ),
    ]


def _fused_backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    scale: float,
) -> list[torch.Tensor]:
    """The query's and key's gradients: the scores' gradient, then native's
    einsum backward as its autograd runs it, the same two ``mm`` calls (the
    same cuBLAS kernels, bits and strides: the key's is ``[K, G]``
    transposed)."""
    query_QHK, key_GK, blocks_QB = primals
    num_queries, num_heads, head_dim = query_QHK.shape
    num_candidates = key_GK.shape[0]
    grad_QHG = kernels.backward(
        tangents[0],
        blocks_QB,
        results[0],
        num_candidates=num_candidates,
        scale=scale,
    )
    grad_MG = grad_QHG.view(num_queries * num_heads, num_candidates)
    grad_query_QHK = torch.mm(grad_MG, key_GK).view(num_queries, num_heads, head_dim)
    grad_key_GK = torch.mm(
        query_QHK.view(num_queries * num_heads, head_dim).t(), grad_MG
    ).t()
    return [grad_query_QHK, grad_key_GK]


def _fused_backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    scale: float,
) -> list[torch.Tensor]:
    query_QHK, key_GK, _ = primals
    num_candidates, head_dim = key_GK.shape
    return [
        torch.empty_like(query_QHK),
        key_GK.new_empty_strided((num_candidates, head_dim), (1, num_candidates)),
    ]


# The whole op on the models' inputs (``covers_fused``): the query, key and
# blocks in, the selected scores out.
_FUSED_OP = TritonOp(
    "qsa_selected_block_scores_fused",
    forward=_fused_forward,
    forward_fake=_fused_forward_fake,
    backward=_fused_backward,
    backward_fake=_fused_backward_fake,
    num_outputs=1,
    grads=(0, 1, None),
    saved_results=(1,),  # not scores_QB
)


def qsa_selected_block_scores(
    query_QHK: torch.Tensor,
    key_GK: torch.Tensor,
    blocks_QB: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """The selected blocks' scores: the fused forward on the inputs
    ``covers_fused`` takes, else native's einsum (with its autograd) and the
    kernels after it; raises ``ValueError`` for inputs the kernels don't take
    (``covers``)."""
    if not covers(query_QHK, key_GK, blocks_QB, scale=scale):
        raise ValueError(
            "triton qsa_selected_block_scores takes contiguous fp32 [Q, H, K] "
            "query and [G, K] key and int64 [Q, B] blocks with Q, B >= 1, "
            f"G >= 2 and H <= {kernels.MAX_HEADS}, and a scale in (0, fp32 max]"
        )
    if covers_fused(query_QHK, key_GK, blocks_QB, scale=scale):
        (scores_QB,) = _FUSED_OP(query_QHK, key_GK, blocks_QB, scale=float(scale))
        return scores_QB
    # Native's GEMM, the same call: the same cuBLAS kernel and bits, and its
    # backward is native's.
    scores_QHG = torch.einsum("qhk,gk->qhg", query_QHK, key_GK)
    (scores_QB,) = _OP(scores_QHG, blocks_QB, scale=float(scale))
    return scores_QB
