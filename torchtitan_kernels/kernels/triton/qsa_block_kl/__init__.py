# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.qsa_block_kl``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.qsa_block_kl import kernels
from torchtitan_kernels.kernels.triton.qsa_block_kl.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """``loss``, then ``stats_Q4`` (fp32: each row's max, log-sum, clamped
    teacher sum and reciprocal) for the backward."""
    return list(kernels.forward(*primals))


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    scores_QB = primals[0]
    return [scores_QB.new_empty(()), scores_QB.new_empty(scores_QB.shape[0], 4)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """``scores_QB``'s gradient."""
    return [kernels.backward(tangents[0], *primals, results[0])]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


_OP = TritonOp(
    "qsa_block_kl",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, None),
    saved_results=(1,),  # not the loss
)


def qsa_block_kl(scores_QB: torch.Tensor, teacher_QB: torch.Tensor) -> torch.Tensor:
    """The summed KL (the teacher takes no gradient); raises ``ValueError``
    for inputs the kernels don't take (``covers``)."""
    if not covers(scores_QB, teacher_QB):
        raise ValueError(
            "triton qsa_block_kl takes contiguous fp32 [Q, B] scores and teacher "
            f"with Q >= 1 and B in {kernels.NUM_BLOCKS}"
        )
    # Native detaches the teacher.
    (loss,) = _OP(scores_QB, teacher_QB.detach())
    return loss
