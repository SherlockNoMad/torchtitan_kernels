# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.attention_residual``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.attention_residual import kernels
from torchtitan_kernels.kernels.triton.attention_residual.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _split(primals: list[torch.Tensor], has_partial: bool):
    # (partial_block_TD or None, block_residual_TND, projection_weight_1D,
    # norm_weight_D)
    return primals if has_partial else [None, *primals]


def _forward_fn(has_partial: bool):
    def forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
        """``out_TD``, then ``rstd_R``, ``probs_R`` and ``sw_D`` (fp32) for
        the backward."""
        return list(kernels.forward(*_split(primals, has_partial), eps=eps))

    def forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
        partial_block_TD, block_residual_TND, *_ = _split(primals, has_partial)
        num_tokens, num_blocks, dim = block_residual_TND.shape
        rows = num_tokens * (num_blocks + has_partial)
        new = block_residual_TND.new_empty
        return [
            new(num_tokens, dim),
            new(rows, dtype=torch.float32),
            new(rows, dtype=torch.float32),
            new(dim, dtype=torch.float32),
        ]

    return forward, forward_fake


def _backward_fn(has_partial: bool):
    def backward(
        primals: list[torch.Tensor],
        results: list[torch.Tensor],
        tangents: list[torch.Tensor],
        eps: float,
    ) -> list[torch.Tensor]:
        """Each primal's gradient, in order. ``results``: ``rstd_R``,
        ``probs_R`` and ``sw_D`` (``saved_results``)."""
        grads = kernels.backward(tangents[0], *_split(primals, has_partial), *results)
        return list(grads if has_partial else grads[1:])

    def backward_fake(
        primals: list[torch.Tensor],
        results: list[torch.Tensor],
        tangents: list[torch.Tensor],
        eps: float,
    ) -> list[torch.Tensor]:
        return [torch.empty(p.shape, dtype=p.dtype, device=p.device) for p in primals]

    return backward, backward_fake


def _op(name: str, has_partial: bool) -> TritonOp:
    forward, forward_fake = _forward_fn(has_partial)
    backward, backward_fake = _backward_fn(has_partial)
    return TritonOp(
        name,
        forward=forward,
        forward_fake=forward_fake,
        backward=backward,
        backward_fake=backward_fake,
        num_outputs=1,
        grads=tuple(range(4 if has_partial else 3)),
        saved_results=(1, 2, 3),  # not out_TD
    )


# With a partial block the primals are (partial_block_TD, block_residual_TND,
# projection_weight_1D, norm_weight_D); without, the last three.
_PARTIAL_OP = _op("attention_residual_partial", True)
_BLOCK_OP = _op("attention_residual_block", False)


def attention_residual(
    partial_block_TD: torch.Tensor | None,
    block_residual_TND: torch.Tensor,
    projection_weight_1D: torch.Tensor,
    norm_weight_D: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """``sum_N softmax_N(rms_norm(v_TND) . (g_D * w_D)) * v_TND``; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(
        partial_block_TD, block_residual_TND, projection_weight_1D, norm_weight_D
    ):
        raise ValueError(
            "triton attention_residual takes bf16 values with 1 to "
            f"{kernels.MAX_ENTRIES} entries and D a multiple of 4 (see "
            "kernels.covers), and bf16 or fp32 weights [1, D] and [D]"
        )
    if partial_block_TD is None:
        (out_TD,) = _BLOCK_OP(
            block_residual_TND, projection_weight_1D, norm_weight_D, eps=eps
        )
    else:
        (out_TD,) = _PARTIAL_OP(
            partial_block_TD,
            block_residual_TND,
            projection_weight_1D,
            norm_weight_D,
            eps=eps,
        )
    return out_TD
