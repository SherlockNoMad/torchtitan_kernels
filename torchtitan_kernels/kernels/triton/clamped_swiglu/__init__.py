# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.clamped_swiglu``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.clamped_swiglu import kernels
from torchtitan_kernels.kernels.triton.clamped_swiglu.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], alpha: float, limit: float
) -> list[torch.Tensor]:
    return [kernels.forward(primals[0], alpha, limit)]


def _forward_fake(
    primals: list[torch.Tensor], alpha: float, limit: float
) -> list[torch.Tensor]:
    gate_up_T2F = primals[0]
    num_tokens, _, hidden_dim = gate_up_T2F.shape
    return [
        torch.empty(
            num_tokens, hidden_dim, dtype=gate_up_T2F.dtype, device=gate_up_T2F.device
        )
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    alpha: float,
    limit: float,
) -> list[torch.Tensor]:
    return [kernels.backward(tangents[0].contiguous(), primals[0], alpha, limit)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    alpha: float,
    limit: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


_OP = TritonOp(
    "clamped_swiglu",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0,),
    # The backward recomputes the activation from gate_up_T2F; the output
    # isn't kept.
    saved_primals=(0,),
    saved_results=(),
)


def clamped_swiglu(
    gate_up_T2F: torch.Tensor, *, alpha: float, limit: float
) -> torch.Tensor:
    """native's ``clamped_swiglu``; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    if not covers(gate_up_T2F):
        raise ValueError(
            "triton clamped_swiglu takes a contiguous bf16 CUDA gate_up_T2F "
            f"[T, 2, F] with T, F >= 1; got {tuple(gate_up_T2F.shape)} "
            f"{gate_up_T2F.dtype} {gate_up_T2F.stride()} on {gate_up_T2F.device}"
        )
    (out_TF,) = _OP(gate_up_T2F, alpha=float(alpha), limit=float(limit))
    return out_TF
