# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.situ_glu``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp
from torchtitan_kernels.kernels.triton.situ_glu import kernels
from torchtitan_kernels.kernels.triton.situ_glu.kernels import covers


def _forward(
    primals: list[torch.Tensor], linear_beta: float | None
) -> list[torch.Tensor]:
    return [kernels.forward(primals[0], linear_beta)]


def _forward_fake(
    primals: list[torch.Tensor], linear_beta: float | None
) -> list[torch.Tensor]:
    num_tokens, _, hidden_dim = primals[0].shape
    return [primals[0].new_empty(num_tokens, hidden_dim)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    linear_beta: float | None,
) -> list[torch.Tensor]:
    return [kernels.backward(tangents[0], primals[0], linear_beta)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    linear_beta: float | None,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0], memory_format=torch.contiguous_format)]


_OP = TritonOp(
    "situ_glu",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0,),
    # The backward recomputes the activation from gate_up_T2F; the output
    # isn't kept.
    saved_results=(),
)


def run(gate_up_T2F: torch.Tensor, *, linear_beta: float | None) -> torch.Tensor:
    """native's ``situ_glu`` with ``beta = 4.0`` on inputs ``covers`` takes,
    unchecked (the interface checks them once)."""
    (out_TF,) = _OP(gate_up_T2F, linear_beta=linear_beta)
    return out_TF


def situ_glu(
    gate_up_T2F: torch.Tensor, *, beta: float, linear_beta: float | None
) -> torch.Tensor:
    """native's ``situ_glu``; raises ``ValueError`` for inputs the kernels
    don't take (``covers``)."""
    if not covers(gate_up_T2F, beta=beta, linear_beta=linear_beta):
        raise ValueError(
            "triton situ_glu takes a contiguous bf16 CUDA gate_up_T2F [T, 2, F] "
            f"with beta={kernels.BETA} and linear_beta={kernels.LINEAR_BETA} "
            f"or None (floats); got {tuple(gate_up_T2F.shape)} "
            f"{gate_up_T2F.dtype} {gate_up_T2F.stride()} on "
            f"{gate_up_T2F.device}, beta={beta!r}, linear_beta={linear_beta!r}"
        )
    return run(gate_up_T2F, linear_beta=linear_beta)
