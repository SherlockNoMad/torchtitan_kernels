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
    return list(kernels.backward(tangents[0].contiguous(), *primals))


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
            "contiguous bf16 x [T, D] and residual [T, 4, D], fp32 post [T, 4] "
            "and comb [T, 4, 4], with T >= 1 and D a multiple of 4 from 128 to "
            f"{kernels.MAX_D}"
        )
    (y_TMD,) = _OP(x_TD, residual_TMD, post_TM, comb_TMM)
    return y_TMD
