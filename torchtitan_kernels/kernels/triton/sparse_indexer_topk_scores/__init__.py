# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.sparse_indexer_topk_scores``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp
from torchtitan_kernels.kernels.triton.sparse_indexer_topk_scores import kernels
from torchtitan_kernels.kernels.triton.sparse_indexer_topk_scores.kernels import (
    covers,
)


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """The gathered key rows and the slots' validity, then the row each slot
    gathers (for the backward)."""
    return list(kernels.gather(*primals))


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    idx_k_SD, topk_TK, gather_TK = primals
    num_tokens, num_slots = topk_TK.shape
    return [
        idx_k_SD.new_empty(num_tokens, num_slots, idx_k_SD.shape[1]),
        torch.empty_like(topk_TK, dtype=torch.bool),
        torch.empty_like(gather_TK),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """``idx_k_SD``'s gradient."""
    (idx_k_SD,) = primals
    (rows_TK,) = results
    return [kernels.gather_backward(tangents[0], rows_TK, idx_k_SD.shape[0])]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


# Native's F.embedding (and the padding rows it gathers): idx_k_SD in, the
# selected keys out, with the slots' validity.
_GATHER = TritonOp(
    "sparse_indexer_topk_scores_gather",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    tangents=(0,),  # the validity takes no gradient
    grads=(0, None, None),
    # idx_k_SD for its row count only: K * R times smaller than the gathered
    # rows (an int argument from its shape fails dynamo's tracing of the
    # autograd function under dynamic shapes).
    saved_primals=(0,),
    saved_results=(2,),  # the rows, not the gathered keys
)


def sparse_indexer_topk_logits(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    idx_w: torch.Tensor,
    topk_indices: torch.Tensor,
    gather_indices_TK: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(logits_THK, valid_TK)``: the selected keys' q . k logits, with
    autograd through native's einsum, and the slots' validity; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(idx_q, idx_k, idx_w, topk_indices, gather_indices_TK):
        raise ValueError(
            "triton sparse_indexer_topk_scores takes contiguous CUDA bf16 idx_q "
            "[T, H, D], idx_k [S, D] and idx_w [T, H] and int32 topk_indices and "
            "gather_indices [T, K], with S >= 1, D a power of 2 in "
            f"[16, {kernels.MAX_HEAD_DIM}] and T * K > "
            f"{kernels.MAX_FEATURE_KERNEL_SLOTS}"
        )
    selected_TKD, valid_TK = _GATHER(idx_k, topk_indices, gather_indices_TK)
    # Native's GEMM, the same call: the same cuBLAS kernel and bits, and its
    # backward is native's.
    logits_THK = torch.einsum("thd,tkd->thk", idx_q, selected_TKD)
    return logits_THK, valid_TK
