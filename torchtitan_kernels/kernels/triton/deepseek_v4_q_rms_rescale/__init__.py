# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.deepseek_v4_q_rms_rescale``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.deepseek_v4_q_rms_rescale import kernels
from torchtitan_kernels.kernels.triton.deepseek_v4_q_rms_rescale.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """``out_THD``, then ``r_TH`` (each head's bf16 rsqrt) for the backward."""
    return list(kernels.forward(primals[0], eps=eps))


def _forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    q_THD = primals[0]
    return [torch.empty_like(q_THD), q_THD.new_empty(q_THD.shape[:2])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    """``q_THD``'s gradient."""
    (q_THD,) = primals
    (r_TH,) = results
    (grad_THD,) = tangents
    if not grad_THD.is_contiguous():
        # Native's product g * q takes a layout from g's strides, which can
        # change its sum's order: run native's backward ops (bitwise with
        # native).
        r_TH1 = r_TH.unsqueeze(-1)
        grad_r = (grad_THD * q_THD).sum(-1, keepdim=True)
        grad_a = -0.5 * grad_r * r_TH1.pow(3)
        grad_s = (grad_a / q_THD.shape[-1]).expand_as(q_THD)
        return [grad_THD * r_TH1 + grad_s * (2.0 * q_THD.pow(1.0))]
    return [kernels.backward(grad_THD, q_THD, r_TH)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0])]


_OP = TritonOp(
    "deepseek_v4_q_rms_rescale",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0,),
    # q and r_TH, not the output.
    saved_results=(1,),
)


def deepseek_v4_q_rms_rescale(q_THD: torch.Tensor, *, eps: float) -> torch.Tensor:
    """``q * rsqrt(mean(q * q, -1) + eps)``; raises ``ValueError`` for inputs
    the kernels don't take (``covers``)."""
    if not covers(q_THD):
        raise ValueError(
            "triton deepseek_v4_q_rms_rescale takes a contiguous bf16 CUDA q [T, H, D] "
            f"with T, H >= 1 and D a multiple of 8 from 128 to {kernels.MAX_HEAD_DIM}"
        )
    (out_THD,) = _OP(q_THD, eps=eps)
    return out_THD
