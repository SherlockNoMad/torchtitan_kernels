# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.gated_residual_read_streams``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.gated_residual_read_streams import kernels
from torchtitan_kernels.kernels.triton.gated_residual_read_streams.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    read_logits_TC, _ = primals
    num_tokens, channels = read_logits_TC.shape
    return [read_logits_TC.new_empty(num_tokens, channels // kernels.NUM_STREAMS)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return list(kernels.backward(tangents[0].contiguous(), *primals))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "gated_residual_read_streams",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    # The backward recomputes the sigmoids from the inputs; the output isn't
    # kept.
    saved_results=(),
)


def gated_residual_read_streams(
    read_logits_TC: torch.Tensor, x_norm_TC: torch.Tensor, num_streams: int
) -> torch.Tensor:
    """native's ``gated_residual_read_streams``; raises ``ValueError`` for
    inputs the kernels don't take (``covers``)."""
    if not covers(read_logits_TC, x_norm_TC, num_streams):
        raise ValueError(
            "triton gated_residual_read_streams takes contiguous bf16 CUDA "
            f"read logits and streams [T, 4 * D] with T >= 1, D a multiple of "
            f"{kernels.DIM_MULTIPLE} and num_streams 4; got "
            f"{tuple(read_logits_TC.shape)} {read_logits_TC.dtype} "
            f"{read_logits_TC.stride()}, {tuple(x_norm_TC.shape)} "
            f"{x_norm_TC.dtype} {x_norm_TC.stride()}, num_streams={num_streams!r}"
        )
    (read_TD,) = _OP(read_logits_TC, x_norm_TC)
    return read_TD
