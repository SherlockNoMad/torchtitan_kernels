# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.inkling2_block_mix``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.inkling2_block_mix import kernels
from torchtitan_kernels.kernels.triton.inkling2_block_mix.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """``out_TQD``, then ``rstd_T`` and ``probs_TQM`` (fp32) for the
    backward."""
    return list(kernels.forward(*primals, eps=eps))


def _forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    query, partial_TD, *blocks_TD = primals
    num_tokens, dim = partial_TD.shape
    num_queries = query.numel() // dim
    new = partial_TD.new_empty
    return [
        new(num_tokens, num_queries, dim, dtype=torch.float32),
        new(num_tokens, dtype=torch.float32),
        new(num_tokens, num_queries, len(blocks_TD) + 1, dtype=torch.float32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    """The query's, the partial block's and each block's gradients."""
    rstd_T, probs_TQM = results
    return list(kernels.backward(tangents[0], *primals, rstd_T=rstd_T, probs=probs_TQM))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty(p.shape, dtype=p.dtype, device=p.device) for p in primals]


# One op per block count: the primals are (query, partial_TD, *blocks_TD), and
# each takes a gradient.
_OPS = {
    num_blocks: TritonOp(
        f"inkling2_block_mix_{num_blocks}",
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=1,
        grads=tuple(range(num_blocks + 2)),
        saved_results=(1, 2),  # not out_TQD
    )
    for num_blocks in range(1, kernels.MAX_BLOCKS + 1)
}


def inkling2_block_mix(
    query: torch.Tensor,
    partial_TD: torch.Tensor,
    *blocks_TD: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``sum_B softmax_B(s_TBD . q_QD / sqrt(D)) * s_TBD``; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(query, partial_TD, *blocks_TD):
        raise ValueError(
            "triton inkling2_block_mix takes an fp32 query [D] or [Q, D] (Q in "
            f"{kernels.QUERIES}), an fp32 or bf16 partial block [T, D] and 1 to "
            f"{kernels.MAX_BLOCKS} fp32 blocks [T, D], contiguous, with D a "
            "multiple of 4 (see kernels.covers)"
        )
    (out_TQD,) = _OPS[len(blocks_TD)](query, partial_TD, *blocks_TD, eps=eps)
    return out_TQD
