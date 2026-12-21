# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.deepseek_v4_hc_post``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.deepseek_v4_hc_post import kernels
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_post.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.empty_like(primals[1])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``x``, ``residual``, ``post`` and ``comb``."""
    (grad_TMD,) = tangents
    if not grad_TMD.is_contiguous():
        # Native's products with the tangent take a layout from its strides,
        # which can change their sums' order: run native's backward ops
        # (bitwise with native).
        return _native_backward(grad_TMD, *primals)
    return list(kernels.backward(grad_TMD, *primals))


def _native_backward(
    grad_TMD: torch.Tensor,
    x_TD: torch.Tensor,
    residual_TMD: torch.Tensor,
    post_TM: torch.Tensor,
    comb_TMM: torch.Tensor,
) -> list[torch.Tensor]:
    """Eager autograd's backward of the native reference, op for op: each
    product's gradient sums over its broadcast dim in fp32, then casts to the
    input's dtype."""
    g_TMD = grad_TMD.to(torch.float32)
    grad_post = (g_TMD * x_TD.unsqueeze(-2)).sum(2, keepdim=True).squeeze(-1)
    grad_x = (
        (g_TMD * post_TM.unsqueeze(-1)).sum(1, keepdim=True).to(x_TD.dtype).squeeze(-2)
    )
    g_TMMD = g_TMD.unsqueeze(1).expand(-1, kernels.M, -1, -1)
    grad_comb = (g_TMMD * residual_TMD.unsqueeze(-2)).sum(3, keepdim=True).squeeze(-1)
    grad_residual = (
        (g_TMMD * comb_TMM.unsqueeze(-1))
        .sum(2, keepdim=True)
        .to(residual_TMD.dtype)
        .squeeze(-2)
    )
    return [g.contiguous() for g in (grad_x, grad_residual, grad_post, grad_comb)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "deepseek_v4_hc_post",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2, 3),
    # The backward reads every input, not the output.
    saved_results=(),
)


def deepseek_v4_hc_post(
    x_TD: torch.Tensor,
    residual_TMD: torch.Tensor,
    post_TM: torch.Tensor,
    comb_TMM: torch.Tensor,
) -> torch.Tensor:
    """``post * x + sum_i comb[:, i] * residual[:, i]``, as native's; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(x_TD, residual_TMD, post_TM, comb_TMM):
        raise ValueError(
            "triton deepseek_v4_hc_post doesn't cover these inputs: it takes "
            "contiguous CUDA bf16 x [T, D] and residual [T, 4, D], fp32 post [T, 4] "
            "and comb [T, 4, 4], with T >= 1 and D a multiple of 4 from 128 to "
            f"{kernels.MAX_D}"
        )
    (y_TMD,) = _OP(x_TD, residual_TMD, post_TM, comb_TMM)
    return y_TMD
