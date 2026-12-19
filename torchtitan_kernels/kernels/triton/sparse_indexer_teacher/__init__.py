# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.sparse_indexer_teacher``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import require_covered, TritonOp
from torchtitan_kernels.kernels.triton.sparse_indexer_teacher import kernels
from torchtitan_kernels.kernels.triton.sparse_indexer_teacher.kernels import covers


def _forward(
    primals: list[torch.Tensor], softmax_scale: float, num_heads: int
) -> list[torch.Tensor]:
    return [kernels.forward(*primals, softmax_scale=softmax_scale, num_heads=num_heads)]


def _forward_fake(
    primals: list[torch.Tensor], softmax_scale: float, num_heads: int
) -> list[torch.Tensor]:
    logits_THK = primals[0]
    t, _, k = logits_THK.shape
    return [logits_THK.new_empty(t, k)]


# No gradient: covers() rejects inputs that require one, so the backward
# never runs.
def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    softmax_scale: float,
    num_heads: int,
) -> list[torch.Tensor]:
    return []


_OP = TritonOp(
    "sparse_indexer_teacher",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward,
    num_outputs=1,
    grads=(None, None, None),
)


def sparse_indexer_teacher(
    logits_THK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    *,
    softmax_scale: float,
    num_heads: int,
) -> torch.Tensor:
    """The head-averaged probabilities ``[T, K]``; raises ``ValueError`` for
    inputs the kernel doesn't take (``covers``)."""
    require_covered(
        "sparse_indexer_teacher",
        covers,
        logits_THK,
        attn_lse_TH,
        valid_TK,
        num_heads=num_heads,
    )
    (p_TK,) = _OP(
        logits_THK,
        attn_lse_TH,
        valid_TK,
        softmax_scale=softmax_scale,
        num_heads=num_heads,
    )
    return p_TK
