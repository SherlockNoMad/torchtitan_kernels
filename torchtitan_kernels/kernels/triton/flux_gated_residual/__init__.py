# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.flux_gated_residual``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.flux_gated_residual import kernels
from torchtitan_kernels.kernels.triton.flux_gated_residual.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    x_BLD = primals[0]
    return [torch.empty(x_BLD.shape, dtype=x_BLD.dtype, device=x_BLD.device)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``y`` and the gate; ``x``'s is the tangent itself
    (``grads``)."""
    y_BLD, gate_B1D = primals
    grad_BLD = tangents[0]
    if grad_BLD.stride(2) != 1:
        grad_BLD = grad_BLD.contiguous()
    return list(kernels.backward(grad_BLD, y_BLD, gate_B1D))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    y_BLD, gate_B1D = primals
    return [
        torch.empty(y_BLD.shape, dtype=y_BLD.dtype, device=y_BLD.device),
        torch.empty(gate_B1D.shape, dtype=gate_B1D.dtype, device=gate_B1D.device),
    ]


_OP = TritonOp(
    "flux_gated_residual",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(("tangent", 0), 0, 1),
    # y and the gate, not x or the output.
    saved_primals=(1, 2),
    saved_results=(),
)


def flux_gated_residual(
    x_BLD: torch.Tensor, y_BLD: torch.Tensor, *, gate_B1D: torch.Tensor
) -> torch.Tensor:
    """``x_BLD + gate_B1D * y_BLD`` as native's; raises ``ValueError`` for
    inputs the kernels don't take (``covers``)."""
    if not covers(x_BLD, y_BLD, gate_B1D):
        raise ValueError(
            "triton flux_gated_residual takes bf16 x and y [B, L, D] and a bf16 "
            "gate [B, 1, D], with unit stride along D, L >= 2, D a multiple of "
            "4 from 512, and L * D at most 2^30; got x "
            f"{tuple(x_BLD.shape)} {x_BLD.dtype} {x_BLD.stride()}, y "
            f"{tuple(y_BLD.shape)} {y_BLD.dtype} {y_BLD.stride()}, gate "
            f"{tuple(gate_B1D.shape)} {gate_B1D.dtype} {gate_B1D.stride()}"
        )
    (out_BLD,) = _OP(x_BLD, y_BLD, gate_B1D)
    return out_BLD
