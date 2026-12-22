# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.gdn_gate``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.gdn_gate import kernels
from torchtitan_kernels.kernels.triton.gdn_gate.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    """``g_TH`` (fp32) and ``beta_TH``; the backward reads ``beta_TH``."""
    return list(kernels.forward(*primals))


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    a_TH, b_TH = primals[0], primals[1]
    return [torch.empty_like(a_TH, dtype=torch.float32), torch.empty_like(b_TH)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``a_TH``, ``b_TH``, ``A_log_H`` and ``dt_bias_H``."""
    a_TH, A_log_H, dt_bias_H = primals
    grad_g_TH, grad_beta_TH = (t.contiguous() for t in tangents)
    return list(
        kernels.backward(grad_g_TH, grad_beta_TH, a_TH, results[0], A_log_H, dt_bias_H)
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    # b's gradient is laid out as beta; dt_bias's is fp32 (kernels.backward).
    a_TH, A_log_H, dt_bias_H = primals
    return [torch.empty_like(t) for t in (a_TH, results[0], A_log_H)] + [
        torch.empty_like(dt_bias_H, dtype=torch.float32)
    ]


_OP = TritonOp(
    "gdn_gate",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, 2, 3),
    # Not b_TH or g_TH.
    saved_primals=(0, 2, 3),
    saved_results=(1,),
)


def gdn_gate(
    a_TH: torch.Tensor,
    b_TH: torch.Tensor,
    A_log_H: torch.Tensor,
    dt_bias_H: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(-exp(A_log_H) * softplus(a_TH + dt_bias_H), sigmoid(b_TH))``; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(a_TH, b_TH, A_log_H, dt_bias_H):
        raise ValueError(
            "triton gdn_gate takes contiguous bf16 a and b [T, H] with T >= 1 and "
            "H >= 2, and fp32 or bf16 A_log and dt_bias [H]"
        )
    g_TH, beta_TH = _OP(a_TH, b_TH, A_log_H, dt_bias_H)
    return g_TH, beta_TH
