# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prototype: Triton stages of torchtitan's vocab-parallel cross-entropy
(``_LossParallelCrossEntropy``) for a future kernel override point. There is
no interface or ``TritonOp`` yet; see README.md.

A rank runs the stages with torchtitan's all-reduces between them, as its
forward does::

    max_T1 = local_max(logits_TV)
    max_T1 = all_reduce(max_T1, MAX)
    target_shifted_T1, non_target_sumexp_T1, target_lane_T = local_target_and_sumexp(
        logits_TV, labels_T, max_T1, vocab_start
    )
    target_shifted_T1 = all_reduce(target_shifted_T1, SUM)
    non_target_sumexp_T1 = all_reduce(non_target_sumexp_T1, SUM)
    loss, lse_T, sum_exp_T1, target_grad_T1 = finalize(
        labels_T, target_shifted_T1, non_target_sumexp_T1, max_T1, reduction, return_lse
    )
    # backward, no collectives:
    grad_TV = backward(logits_TV, labels_T, target_lane_T, max_T1, sum_exp_T1,
                       target_grad_T1, grad_output, grad_lse_T, reduction)

bf16 and fp32 logits. Each output is bit for bit the eager code's
(``reference.py`` copies it) on the target ``kernels.py`` names.
"""

import torch
import torch.nn.functional as F

from torchtitan_kernels.kernels.triton.vocab_parallel_cross_entropy.kernels import (
    backward,
    covers,
    IGNORE_INDEX,
    local_max,
    local_target_and_sumexp,
    row_sum_layout,
)

# torchtitan's target probability at and above which the target gradient is
# -p_non_target.
HIGH_PROB_THRESHOLD = 1 / 4

__all__ = [
    "backward",
    "covers",
    "finalize",
    "IGNORE_INDEX",
    "local_max",
    "local_target_and_sumexp",
    "row_sum_layout",
]


def finalize(
    labels_T: torch.Tensor,
    target_shifted_T1: torch.Tensor,
    non_target_sumexp_T1: torch.Tensor,
    max_T1: torch.Tensor,
    reduction: str,
    return_lse: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """``(loss, lse_T, sum_exp_T1, target_grad_T1)`` from the all-reduced
    ``[T]``-sized statistics: torchtitan's forward tail, the same torch ops
    (``lse_T`` is None without ``return_lse``). ``sum_exp_T1`` and
    ``target_grad_T1`` are what ``backward`` reads."""
    ignored = labels_T == IGNORE_INDEX
    nll = F.softplus(torch.log(non_target_sumexp_T1) - target_shifted_T1)
    result = torch.where(ignored, 0, nll.squeeze(-1))
    target_exp = torch.exp(target_shifted_T1)
    sum_exp_T1 = non_target_sumexp_T1 + torch.where(
        ignored.unsqueeze(-1), 0, target_exp
    )
    target_prob = target_exp / sum_exp_T1
    target_grad_T1 = torch.where(
        target_prob < HIGH_PROB_THRESHOLD,
        target_prob - 1,
        -non_target_sumexp_T1 / sum_exp_T1,
    )
    loss = result if reduction == "none" else result.sum()
    lse_T = None
    if return_lse:
        lse_T = torch.where(ignored, 0, (max_T1 + torch.log(sum_exp_T1)).squeeze(-1))
    return loss, lse_T, sum_exp_T1, target_grad_T1
