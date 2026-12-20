# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.flux_adaln_modulate``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.flux_adaln_modulate import kernels
from torchtitan_kernels.kernels.triton.flux_adaln_modulate.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """The output, then each row's mean and rstd for the backward."""
    return list(kernels.forward(*primals))


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    x_BLD = primals[0]
    B, L, D = x_BLD.shape
    mean = x_BLD.new_empty(B * L, dtype=torch.float32)
    return [x_BLD.new_empty(B, L, D), mean, torch.empty_like(mean)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``x_BLD``, ``scale_B1D`` and ``shift_B1D``."""
    x_BLD, scale_B1D = primals
    mean, rstd = results
    return list(
        kernels.backward(tangents[0].contiguous(), x_BLD, scale_B1D, mean, rstd)
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    x_BLD = primals[0]
    B, L, D = x_BLD.shape
    return [
        x_BLD.new_empty(B, L, D),
        x_BLD.new_empty(B, 1, D),
        x_BLD.new_empty(B, 1, D),
    ]


_OP = TritonOp(
    "flux_adaln_modulate",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2),
    # x, the scale and each row's mean and rstd, not the shift or the output.
    saved_primals=(0, 1),
    saved_results=(1, 2),
)


def flux_adaln_modulate(
    x_BLD: torch.Tensor, *, scale_B1D: torch.Tensor, shift_B1D: torch.Tensor
) -> torch.Tensor:
    """``(1 + scale_B1D) * layer_norm(x_BLD) + shift_B1D`` as native's; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(x_BLD, scale_B1D, shift_B1D):
        raise ValueError(
            "triton flux_adaln_modulate takes bf16 x [B, L, D] and scale and shift "
            "[B, 1, D], each with unit stride along D, with D a multiple of 512 up "
            "to 8192, x 8-byte aligned if contiguous, and B * L * D <= 2^30"
        )
    (out_BLD,) = _OP(x_BLD, scale_B1D, shift_B1D)
    return out_BLD
