# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.inkling2_dynamic_convolution``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.inkling2_dynamic_convolution import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``x_TD``, ``static_KD`` and ``taps_TJK``."""
    return list(kernels.backward(tangents[0].contiguous(), *primals))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    x_TD, static_KD, taps_TJK, _ = primals
    return [
        torch.empty_like(x_TD),
        torch.empty_like(static_KD),
        torch.empty_like(taps_TJK),
    ]


# Primals: x_TD, static_KD, taps_TJK, positions_T (no gradient).
_OP = TritonOp(
    "inkling2_dynamic_convolution",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2, None),
    # The backward reads every input, not the output.
    saved_results=(),
)


def inkling2_dynamic_convolution(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
) -> torch.Tensor:
    """``(conv(x_TD) + x_TD) / sqrt(2 K + 1)``, for inputs ``kernels.covers``
    takes."""
    (out_TD,) = _OP(x_TD, static_KD, taps_TJK, positions_T)
    return out_TD
