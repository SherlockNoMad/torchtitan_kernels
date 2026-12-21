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


def _inputs(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """``query``, ``partial_TD`` and the blocks, from the op's primals: those
    with a view of the fp32 partial block after it and of each block after
    the block (see ``_OPS``)."""
    query, partial_TD, *rest = primals
    if partial_TD.dtype == torch.float32:
        rest = rest[1:]
    return [query, partial_TD, *rest[::2]]


def _forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """``out_TQD``, then ``rstd_T`` and ``probs_TQM`` (fp32) for the
    backward."""
    return list(kernels.forward(*_inputs(primals), eps=eps))


def _forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    query, partial_TD, *blocks_TD = _inputs(primals)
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
    """The query's gradient, the partial block's (two terms for an fp32
    partial block) and each block's two terms (``kernels.backward``)."""
    rstd_T, probs_TQM = results
    return list(kernels.backward(tangents[0], *primals, rstd_T=rstd_T, probs=probs_TQM))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    query, partial_TD, *blocks_TD = primals
    split_partial = partial_TD.dtype == torch.float32
    grads = [query, *[partial_TD] * (1 + split_partial)]
    grads += [b for b in blocks_TD for _ in range(2)]
    return [torch.empty(g.shape, dtype=g.dtype, device=g.device) for g in grads]


# Native reads each block twice, in its score's multiply and then in the
# output's, and an fp32 partial block twice, in the square and then in the
# multiply (a bf16 one once, by its cast). So autograd gets each of these
# inputs' gradient as two terms, the later read's first, and adds each to
# what the input's other uses passed before: in Inkling 2 the later mixes
# read the same blocks, and the layer's residual reads the MLP mix's partial
# block. One summed gradient would round differently. So each such input is
# a primal twice, the second time as a view (torch.compile doesn't trace one
# tensor passed twice): the backward's first term reaches the input, and its
# second, through the view's node, comes next, as native's do. One op per
# block count and partial dtype: the primals are (query, partial_TD[, its
# view], b0, b0's view, ...), and each takes a gradient.
_OPS = {
    (num_blocks, split_partial): TritonOp(
        f"inkling2_block_mix_{num_blocks}{'_split_partial' if split_partial else ''}",
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=1,
        grads=tuple(range(2 + split_partial + 2 * num_blocks)),
        # query, partial_TD and the blocks, not the views
        saved_primals=(
            0,
            1,
            *range(2 + split_partial, 2 + split_partial + 2 * num_blocks, 2),
        ),
        saved_results=(1, 2),  # not out_TQD
    )
    for num_blocks in range(1, kernels.MAX_BLOCKS + 1)
    for split_partial in (False, True)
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
    split_partial = partial_TD.dtype == torch.float32
    primals = [query, partial_TD]
    if split_partial:
        primals.append(partial_TD.view_as(partial_TD))
    for b in blocks_TD:
        primals += [b, b.view_as(b)]
    (out_TQD,) = _OPS[len(blocks_TD), split_partial](*primals, eps=eps)
    return out_TQD
