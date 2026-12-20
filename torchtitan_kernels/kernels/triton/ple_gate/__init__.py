# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.ple_gate``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.ple_gate import kernels
from torchtitan_kernels.kernels.triton.ple_gate.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """``gated_TC`` and ``out_TC``, then the tensors the backward takes
    (``kernels.SAVED``)."""
    gated_TC, out_TC, saved = kernels.forward(*primals, eps=eps)
    return [gated_TC, out_TC, *(saved[name] for name in kernels.SAVED)]


def _forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    key_TC, _, value_TD = primals[:3]
    num_tokens = key_TC.shape[0]
    num_streams = key_TC.shape[1] // value_TD.shape[1]
    score_sum_TS = key_TC.new_empty(num_tokens, num_streams)
    rstds = [
        key_TC.new_empty(num_tokens * num_streams, dtype=torch.float32)
        for _ in range(3)
    ]
    return [torch.empty_like(key_TC), torch.empty_like(key_TC), score_sum_TS, *rstds]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    """The gradients of key, x, value and the three weights."""
    gated_TC, *saved_tensors = results
    saved = dict(zip(kernels.SAVED, saved_tensors, strict=True))
    grad_gated_TC, grad_out_TC = (t.contiguous() for t in tangents)
    return list(kernels.backward(grad_gated_TC, grad_out_TC, *primals, gated_TC, saved))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "ple_gate",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, 2, 3, 4, 5),
    # gated_TC and kernels.SAVED, not out_TC.
    saved_results=(0, *range(2, 2 + len(kernels.SAVED))),
)


def ple_gate(
    key_TC: torch.Tensor,
    x_TC: torch.Tensor,
    value_TD: torch.Tensor,
    norm_key_weight_C: torch.Tensor,
    norm_query_weight_C: torch.Tensor,
    norm_conv_weight_C: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(gated_TC, out_TC)`` as native's; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    primals = (
        key_TC,
        x_TC,
        value_TD,
        norm_key_weight_C,
        norm_query_weight_C,
        norm_conv_weight_C,
    )
    if not covers(*primals):
        raise ValueError(
            "triton ple_gate takes contiguous bf16 key and x [T, C] with T >= 1, "
            "value [T, D] and weights [C], where C = S * D with S <= 4 and D a "
            "multiple of 8 from 128 below 12288"
        )
    gated_TC, out_TC = _OP(*primals, eps=eps)
    return gated_TC, out_TC
