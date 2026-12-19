# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.shared_expert_gate``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp
from torchtitan_kernels.kernels.triton.shared_expert_gate import kernels
from torchtitan_kernels.kernels.triton.shared_expert_gate.kernels import covers


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.empty_like(primals[1])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``gate_T1`` and ``out_TD``."""
    gate_T1, out_TD = primals
    (grad_TD,) = tangents
    if not grad_TD.is_contiguous():
        # Native's product dy * out takes a layout from dy's strides, which
        # can change the sum's order: run native's ops (bitwise with native).
        s_T1 = torch.sigmoid(gate_T1)
        grad_s_T1 = (grad_TD * out_TD).sum(dim=1, keepdim=True)
        return [
            torch.ops.aten.sigmoid_backward(grad_s_T1, s_T1),
            grad_TD * s_T1,
        ]
    return list(kernels.backward(gate_T1, out_TD, grad_TD))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "shared_expert_gate",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    saved_results=(),  # not y_TD
)


def shared_expert_gate(gate_T1: torch.Tensor, out_TD: torch.Tensor) -> torch.Tensor:
    """``sigmoid(gate_T1) * out_TD``; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    if not covers(gate_T1, out_TD):
        raise ValueError(
            "triton shared_expert_gate takes contiguous bf16 gate [T, 1] and out "
            "[T, D] with T >= 1 and D a multiple of 8 from 128 to 65536"
        )
    (y_TD,) = _OP(gate_T1, out_TD)
    return y_TD
