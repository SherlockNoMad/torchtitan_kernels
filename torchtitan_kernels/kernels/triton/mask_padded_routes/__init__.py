# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.mask_padded_routes``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.mask_padded_routes import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return list(kernels.forward(*primals))


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    topk_expert_ids_TK, topk_scores_TK, _ = primals
    return [torch.empty_like(topk_expert_ids_TK), torch.empty_like(topk_scores_TK)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The scores' gradient; ``primals`` is ``[padding_mask_T]`` alone (the
    op saves only it)."""
    (padding_mask_T,) = primals
    (grad_TK,) = tangents
    return [kernels.backward(grad_TK.contiguous(), padding_mask_T)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    (grad_TK,) = tangents
    return [torch.empty_like(grad_TK, memory_format=torch.contiguous_format)]


_OP = TritonOp(
    "mask_padded_routes",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(None, 0, None),  # only the scores take a gradient
    tangents=(1,),  # the ids output takes no gradient
    # The backward reads only the padding mask, as native's masked_fill
    # backward does.
    saved_primals=(2,),
    saved_results=(),
)


def mask_padded_routes(
    topk_expert_ids_TK: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    padding_mask_T: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Padding tokens' routes get expert id -1 and score 0; raises
    ``ValueError`` for inputs the kernels don't take (``kernels.covers``)."""
    if not kernels.covers(topk_expert_ids_TK, topk_scores_TK, padding_mask_T):
        raise ValueError(
            "mask_padded_routes (triton) takes contiguous CUDA tensors on one "
            "device: int64 topk_expert_ids_TK [T, K], bf16 or fp32 "
            "topk_scores_TK of the same shape, and a bool padding_mask_T "
            f"[T]; got ids {topk_expert_ids_TK.dtype} "
            f"{tuple(topk_expert_ids_TK.shape)} on {topk_expert_ids_TK.device} "
            f"(contiguous: {topk_expert_ids_TK.is_contiguous()}), scores "
            f"{topk_scores_TK.dtype} {tuple(topk_scores_TK.shape)} on "
            f"{topk_scores_TK.device} (contiguous: "
            f"{topk_scores_TK.is_contiguous()}), padding_mask_T "
            f"{padding_mask_T.dtype} {tuple(padding_mask_T.shape)} on "
            f"{padding_mask_T.device} (contiguous: "
            f"{padding_mask_T.is_contiguous()})."
        )
    ids_out_TK, scores_out_TK = _OP(topk_expert_ids_TK, topk_scores_TK, padding_mask_T)
    return ids_out_TK, scores_out_TK
