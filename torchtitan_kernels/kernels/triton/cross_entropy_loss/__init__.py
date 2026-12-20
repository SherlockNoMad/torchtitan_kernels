# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.cross_entropy_loss``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.cross_entropy_loss import kernels
from torchtitan_kernels.kernels.triton.cross_entropy_loss.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], ignore_index: int) -> list[torch.Tensor]:
    """``loss``, then ``max_T`` and ``log_sum_T`` (fp32) for the backward."""
    pred_TV, labels_T = primals
    return list(kernels.forward(pred_TV, labels_T, ignore_index=ignore_index))


def _forward_fake(primals: list[torch.Tensor], ignore_index: int) -> list[torch.Tensor]:
    pred_TV = primals[0]
    num_tokens = pred_TV.shape[0]
    return [
        pred_TV.new_empty((), dtype=torch.float32),
        pred_TV.new_empty(num_tokens, dtype=torch.float32),
        pred_TV.new_empty(num_tokens, dtype=torch.float32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    ignore_index: int,
) -> list[torch.Tensor]:
    """``pred_TV``'s gradient."""
    pred_TV, labels_T = primals
    max_T, log_sum_T = results
    return [
        kernels.backward(
            tangents[0], pred_TV, labels_T, max_T, log_sum_T, ignore_index=ignore_index
        )
    ]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    ignore_index: int,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


_OP = TritonOp(
    "cross_entropy_loss",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, None),
    saved_results=(1, 2),  # not the loss
)


def cross_entropy_loss(
    pred_TV: torch.Tensor, labels_T: torch.Tensor, *, ignore_index: int
) -> torch.Tensor:
    """The summed cross-entropy of the fp32-upcast logits; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(pred_TV, labels_T):
        raise ValueError(
            "triton cross_entropy_loss takes contiguous bf16 or fp32 [T, V] logits "
            f"with T >= 1 and V >= {kernels.MIN_VOCAB}, and int64 labels [T]"
        )
    (loss,) = _OP(pred_TV, labels_T, ignore_index=ignore_index)
    return loss
