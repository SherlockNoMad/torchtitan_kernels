# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.sparse_indexer_scores``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp
from torchtitan_kernels.kernels.triton.sparse_indexer_scores import kernels
from torchtitan_kernels.kernels.triton.sparse_indexer_scores.kernels import covers


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """``scores_TK``."""
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    logits_THK = primals[0]
    return [logits_THK.new_empty(logits_THK.shape[0], logits_THK.shape[2])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """``logits_THK``'s and ``idx_w_TH``'s gradients."""
    return list(kernels.backward(tangents[0], *primals))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0]), torch.empty_like(primals[1])]


_OP = TritonOp(
    "sparse_indexer_scores",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, None),
    saved_results=(),  # not scores_TK
)


def sparse_indexer_scores(
    logits_THK: torch.Tensor, idx_w_TH: torch.Tensor, valid_TK: torch.Tensor
) -> torch.Tensor:
    """The scores; raises ``ValueError`` for inputs the kernels don't take
    (``covers``)."""
    if not covers(logits_THK, idx_w_TH, valid_TK):
        raise ValueError(
            "triton sparse_indexer_scores takes contiguous bf16 logits [T, H, K] "
            "and weights [T, H] and a bool mask [T, K], with T >= 1 and (H, K) "
            f"in {kernels.HEADS_SLOTS}"
        )
    (scores_TK,) = _OP(logits_THK, idx_w_TH, valid_TK)
    return scores_TK
