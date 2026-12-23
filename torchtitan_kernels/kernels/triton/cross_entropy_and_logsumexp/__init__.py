# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.cross_entropy_and_logsumexp``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.cross_entropy_and_logsumexp import kernels
from torchtitan_kernels.kernels.triton.cross_entropy_and_logsumexp.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], ignore_index: int, save_softmax_sum: bool
) -> list[torch.Tensor]:
    """``ce`` and ``lse_out_T``, then ``amax_T``, ``lse_T`` and
    ``softmax_sum_T`` (fp32) for the backward."""
    pred_TV, labels_T = primals
    return list(
        kernels.forward(
            pred_TV,
            labels_T,
            ignore_index=ignore_index,
            save_softmax_sum=save_softmax_sum,
        )
    )


def _forward_fake(
    primals: list[torch.Tensor], ignore_index: int, save_softmax_sum: bool
) -> list[torch.Tensor]:
    pred_TV = primals[0]
    num_tokens = pred_TV.shape[0]
    return [pred_TV.new_empty((), dtype=torch.float32)] + [
        pred_TV.new_empty(num_tokens, dtype=torch.float32) for _ in range(4)
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    ignore_index: int,
    save_softmax_sum: bool,
) -> list[torch.Tensor]:
    """``pred_TV``'s gradient."""
    pred_TV, labels_T = primals
    amax_T, lse_T, softmax_sum_T = results
    grad_ce, grad_lse_T = tangents
    return [
        kernels.backward(
            grad_ce,
            grad_lse_T,
            pred_TV,
            labels_T,
            amax_T,
            lse_T,
            softmax_sum_T,
            ignore_index=ignore_index,
        )
    ]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    ignore_index: int,
    save_softmax_sum: bool,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


_OP = TritonOp(
    "cross_entropy_and_logsumexp",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, None),
    saved_results=(2, 3, 4),  # not the outputs
)


def cross_entropy_and_logsumexp(
    pred_TV: torch.Tensor, labels_T: torch.Tensor, *, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(ce, lse_T)``; raises ``ValueError`` for inputs the kernels don't
    take (``covers``)."""
    if not covers(pred_TV, labels_T):
        raise ValueError(
            "triton cross_entropy_and_logsumexp takes contiguous bf16 or fp32 "
            f"[T, V] logits with T >= 1 and {kernels.MIN_VOCAB} <= V <= "
            f"{kernels.MAX_VOCAB}, and int64 labels [T]"
        )
    # The softmax's row sum only feeds the backward: a call autograd won't
    # record doesn't compute it. The backward takes save_softmax_sum with the
    # other scalars; it's True whenever one runs.
    save_softmax_sum = torch.is_grad_enabled() and pred_TV.requires_grad
    ce, lse_T = _OP(
        pred_TV,
        labels_T,
        ignore_index=ignore_index,
        save_softmax_sum=save_softmax_sum,
    )
    return ce, lse_T
