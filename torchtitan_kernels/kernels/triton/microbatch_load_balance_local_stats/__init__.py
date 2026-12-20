# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of
``torchtitan_kernels.interfaces.microbatch_load_balance_local_stats``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.microbatch_load_balance_local_stats import (
    kernels,
)
from torchtitan_kernels.kernels.triton.microbatch_load_balance_local_stats.kernels import (
    covers,
)
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """``counts_E`` and ``prob_sums_E``, then ``norm_T`` (fp32, each token's
    L1 norm) for the backward. ``primals``: the scores, the routing map and,
    if padded, the padding mask."""
    scores_TE, routing_map_TE, *padding_mask_T = primals
    return list(
        kernels.forward(
            scores_TE, routing_map_TE, padding_mask_T[0] if padding_mask_T else None
        )
    )


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    scores_TE = primals[0]
    num_tokens, num_experts = scores_TE.shape
    return [
        scores_TE.new_empty(num_experts),
        scores_TE.new_empty(num_experts),
        scores_TE.new_empty(num_tokens),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The scores' gradient, from ``prob_sums_E``'s tangent."""
    scores_TE, *padding_mask_T = primals
    return [
        kernels.backward(
            tangents[0],
            scores_TE,
            padding_mask_T[0] if padding_mask_T else None,
            results[0],
        )
    ]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


# One op per padding pattern: the mask is a primal only when there is one.
_OPS = {
    padded: TritonOp(
        "microbatch_load_balance_local_stats" + ("_padded" if padded else ""),
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=2,
        grads=(0, None, None) if padded else (0, None),
        tangents=(1,),  # the counts take no gradient
        # The scores and the padding mask, not the routing map; norm_T, not
        # the outputs.
        saved_primals=(0, 2) if padded else (0,),
        saved_results=(2,),
    )
    for padded in (False, True)
}


def microbatch_load_balance_local_stats(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(counts_E, prob_sums_E)``; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    if not covers(scores_TE, routing_map_TE, padding_mask_T):
        raise ValueError(
            "triton microbatch_load_balance_local_stats takes contiguous, 16-byte "
            "aligned fp32 scores [T, E] with T >= 1 and E in "
            f"{kernels.EXPERTS}, a contiguous bool routing map [T, E] and a "
            "contiguous bool padding mask [T] or None"
        )
    if padding_mask_T is None:
        return _OPS[False](scores_TE, routing_map_TE)
    return _OPS[True](scores_TE, routing_map_TE, padding_mask_T)
