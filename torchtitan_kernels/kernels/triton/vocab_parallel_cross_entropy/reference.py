# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The eager reference: the body of torchtitan's
``_LossParallelCrossEntropy`` forward and backward
(``torchtitan/components/loss.py``), op for op, split at its three
all-reduces so that one process can run a TP group's ranks in lockstep, with
the all-reduces combining the ranks' partials in rank order (a TP group of 1
is the identity)."""

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100
_HIGH_PROB_THRESHOLD = 1 / 4


def _target_mask(target_lane, local_vocab_size):
    lanes = torch.arange(local_vocab_size, device=target_lane.device)
    return lanes == target_lane.unsqueeze(-1)


def local_max(logits):
    return torch.amax(logits, dim=-1, keepdim=True).float()


def local_target(logits, labels, local_max, vocab_start, local_vocab_size):
    """``(ignored, target_lane, target_shifted)`` before its all-reduce."""
    ignored = labels == IGNORE_INDEX
    safe_labels = torch.where(ignored, 0, labels)
    out_of_range = (
        ignored
        | (safe_labels < vocab_start)
        | (safe_labels >= vocab_start + local_vocab_size)
    )
    local_labels = torch.where(out_of_range, 0, safe_labels - vocab_start)
    target_lane = torch.where(out_of_range, -1, local_labels)
    local_target_shifted = (
        logits.gather(-1, local_labels.unsqueeze(-1)).squeeze(-1).float()
        - local_max[:, 0]
    )
    target_shifted = torch.where(out_of_range, 0, local_target_shifted)
    return ignored, target_lane, target_shifted.unsqueeze(-1)


def local_sumexp(logits, local_max, target_lane, local_vocab_size):
    """``non_target_sumexp`` before its all-reduce."""
    is_target = _target_mask(target_lane, local_vocab_size)
    exp_shifted = torch.exp(logits.float() - local_max)
    return torch.where(is_target, 0, exp_shifted).sum(dim=-1, keepdim=True)


def finalize(
    ignored, target_shifted, non_target_sumexp, local_max, reduction, return_lse
):
    """``(loss, lse, sum_exp, target_grad)`` after the all-reduces."""
    nll = F.softplus(torch.log(non_target_sumexp) - target_shifted)
    result = torch.where(ignored, 0, nll.squeeze(-1))
    target_exp = torch.exp(target_shifted)
    sum_exp = non_target_sumexp + torch.where(ignored.unsqueeze(-1), 0, target_exp)
    target_prob = target_exp / sum_exp
    target_grad = torch.where(
        target_prob < _HIGH_PROB_THRESHOLD,
        target_prob - 1,
        -non_target_sumexp / sum_exp,
    )
    loss = result if reduction == "none" else result.sum()
    lse = None
    if return_lse:
        lse = (local_max + torch.log(sum_exp)).squeeze(-1)
        lse = torch.where(ignored, 0, lse)
    return loss, lse, sum_exp, target_grad


def backward(
    labels,
    logits,
    target_lane,
    local_max,
    sum_exp,
    target_grad,
    grad_output,
    grad_lse,
    reduction,
    return_lse,
    logits_dtype,
):
    probs = torch.exp(logits.float() - local_max) / sum_exp
    is_target = _target_mask(target_lane, logits.shape[-1])
    grad_logits = torch.where(is_target, target_grad, probs)
    if reduction == "none":
        grad_output = grad_output.unsqueeze(-1)
    grad_output = torch.where((labels != IGNORE_INDEX).unsqueeze(-1), grad_output, 0)
    grad_logits.mul_(grad_output)
    if return_lse:
        assert grad_lse is not None
        grad_lse = torch.where(labels != IGNORE_INDEX, grad_lse, 0)
        grad_logits.add_(probs * grad_lse.unsqueeze(-1))
    return grad_logits.to(logits_dtype)


def all_reduce_max(parts):
    out = parts[0]
    for p in parts[1:]:
        out = torch.maximum(out, p)
    return out


def all_reduce_sum(parts):
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def forward_tp(shards, labels, vocab_starts, reduction, return_lse):
    """The forward of a TP group whose rank r holds ``shards[r]`` (its vocab
    from ``vocab_starts[r]``): a dict of the outputs and the saved tensors
    (``target_lane`` and the pre-all-reduce partials per rank)."""
    max_T1 = all_reduce_max([local_max(x) for x in shards])
    targets = [
        local_target(x, labels, max_T1, s, x.shape[-1])
        for x, s in zip(shards, vocab_starts)
    ]
    target_lanes = [t[1] for t in targets]
    target_parts = [t[2] for t in targets]
    target_shifted = all_reduce_sum(target_parts)
    sumexp_parts = [
        local_sumexp(x, max_T1, lane, x.shape[-1])
        for x, lane in zip(shards, target_lanes)
    ]
    non_target_sumexp = all_reduce_sum(sumexp_parts)
    loss, lse, sum_exp, target_grad = finalize(
        targets[0][0], target_shifted, non_target_sumexp, max_T1, reduction, return_lse
    )
    return {
        "loss": loss,
        "lse": lse,
        "max": max_T1,
        "target_shifted": target_shifted,
        "non_target_sumexp": non_target_sumexp,
        "sum_exp": sum_exp,
        "target_grad": target_grad,
        "target_lane": target_lanes,
        "target_shifted_part": target_parts,
        "non_target_sumexp_part": sumexp_parts,
    }


def backward_tp(shards, labels, fwd, grad_output, grad_lse, reduction, return_lse):
    """Each rank's logits gradient."""
    return [
        backward(
            labels,
            x,
            lane,
            fwd["max"],
            fwd["sum_exp"],
            fwd["target_grad"],
            grad_output,
            grad_lse,
            reduction,
            return_lse,
            x.dtype,
        )
        for x, lane in zip(shards, fwd["target_lane"])
    ]
