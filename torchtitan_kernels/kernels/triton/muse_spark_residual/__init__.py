# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.muse_spark_residual``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.muse_spark_residual import kernels
from torchtitan_kernels.kernels.triton.muse_spark_residual.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], temperature: float, eps: float
) -> list[torch.Tensor]:
    """``output_TD``; the backward recomputes the coefficients from the gate."""
    return [kernels.forward(*primals, temperature=temperature, eps=eps)]


def _forward_fake(
    primals: list[torch.Tensor], temperature: float, eps: float
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    temperature: float,
    eps: float,
) -> list[torch.Tensor]:
    """The gradients of the stream, the branch and the gate."""
    grad_TD = tangents[0].contiguous()
    return list(kernels.backward(grad_TD, *primals, temperature=temperature, eps=eps))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    temperature: float,
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "muse_spark_residual",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2),
    saved_results=(),  # not output_TD
)


def muse_spark_residual(
    stream_TD: torch.Tensor,
    branch_TD: torch.Tensor,
    gate_D: torch.Tensor,
    *,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """``alpha_1D * stream_TD + beta_1D * branch_TD`` as native's; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(stream_TD, branch_TD, gate_D):
        raise ValueError(
            "triton muse_spark_residual takes contiguous fp32 stream and bf16 "
            "branch [T, D] with T >= 1, and a bf16 gate [D], D a multiple of 4"
        )
    (output_TD,) = _OP(stream_TD, branch_TD, gate_D, temperature=temperature, eps=eps)
    return output_TD
