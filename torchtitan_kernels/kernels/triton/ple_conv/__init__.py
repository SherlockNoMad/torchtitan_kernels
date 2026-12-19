# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.ple_conv``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.ple_conv import kernels
from torchtitan_kernels.kernels.triton.ple_conv.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import require_covered, TritonOp


def _forward(primals: list[torch.Tensor], dilation: int) -> list[torch.Tensor]:
    """``out_TC``, then the taps' masks ``mask_T`` (uint8) and the fp32
    weight ``weight_WC`` for the backward."""
    return list(kernels.forward(*primals, dilation=dilation))


def _forward_fake(primals: list[torch.Tensor], dilation: int) -> list[torch.Tensor]:
    gated_TC, _, _, conv_weight_C1W = primals
    num_tokens, channels = gated_TC.shape
    return [
        torch.empty_like(gated_TC),
        gated_TC.new_empty(num_tokens, dtype=torch.uint8),
        gated_TC.new_empty(conv_weight_C1W.shape[-1], channels, dtype=torch.float32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    dilation: int,
) -> list[torch.Tensor]:
    """Normed's and the weight's gradients (gated's is the tangent)."""
    normed_TC = primals[1]
    _, mask_T, weight_WC = results
    return list(
        kernels.backward(
            tangents[0].contiguous(), normed_TC, mask_T, weight_WC, dilation=dilation
        )
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    dilation: int,
) -> list[torch.Tensor]:
    _, normed_TC, _, conv_weight_C1W = primals
    return [torch.empty_like(normed_TC), torch.empty_like(conv_weight_C1W)]


# Primals: gated_TC (its gradient is the output's), normed_TC,
# document_positions_T (no gradient), conv_weight_C1W.
_OP = TritonOp(
    "ple_conv",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(("tangent", 0), 0, None, 1),
)


def ple_conv(
    gated_TC: torch.Tensor,
    normed_TC: torch.Tensor,
    document_positions_T: torch.Tensor,
    conv_weight_C1W: torch.Tensor,
    *,
    dilation: int,
) -> torch.Tensor:
    """``gated_TC + silu(causal_depthwise_conv(normed_TC))``; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    require_covered(
        "ple_conv",
        covers,
        gated_TC,
        normed_TC,
        document_positions_T,
        conv_weight_C1W,
        dilation,
    )
    (out_TC,) = _OP(
        gated_TC, normed_TC, document_positions_T, conv_weight_C1W, dilation=dilation
    )
    return out_TC
