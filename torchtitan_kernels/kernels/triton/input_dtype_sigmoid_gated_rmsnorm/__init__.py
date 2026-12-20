# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.input_dtype_sigmoid_gated_rmsnorm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.input_dtype_sigmoid_gated_rmsnorm import kernels
from torchtitan_kernels.kernels.triton.input_dtype_sigmoid_gated_rmsnorm.kernels import (
    covers,
)
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """``out_THV``, then ``rstd_M`` (fp32, one per row) for the backward."""
    x_THV, gate_THV, weight_V = primals
    return list(kernels.forward(x_THV, gate_THV, weight_V, eps=eps))


def _forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    x_THV = primals[0]
    num_rows = x_THV.numel() // x_THV.shape[-1]
    return [
        torch.empty(x_THV.shape, dtype=x_THV.dtype, device=x_THV.device),
        x_THV.new_empty(num_rows, dtype=torch.float32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    """``x_THV``'s, ``gate_THV``'s and ``weight_V``'s gradients."""
    x_THV, gate_THV, weight_V = primals
    return list(kernels.backward(tangents[0], x_THV, gate_THV, weight_V, results[0]))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    x_THV, gate_THV, weight_V = primals
    return [
        torch.empty(x_THV.shape, dtype=x_THV.dtype, device=x_THV.device),
        torch.empty(gate_THV.shape, dtype=gate_THV.dtype, device=gate_THV.device),
        torch.empty_like(weight_V),
    ]


_OP = TritonOp(
    "input_dtype_sigmoid_gated_rmsnorm",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2),
    saved_results=(1,),  # not out_THV
)


def input_dtype_sigmoid_gated_rmsnorm(
    x_THV: torch.Tensor, gate_THV: torch.Tensor, weight_V: torch.Tensor, *, eps: float
) -> torch.Tensor:
    """``(rms_norm(x_THV).to(x.dtype) * weight_V) * sigmoid(gate_THV)``;
    raises ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(x_THV, gate_THV, weight_V):
        raise ValueError(
            "triton input_dtype_sigmoid_gated_rmsnorm takes bf16 x and gate [T, H, 128] with T, H >= 1, "
            "x contiguous, and a bf16 weight [128]"
        )
    (out_THV,) = _OP(x_THV, gate_THV, weight_V, eps=eps)
    return out_THV
