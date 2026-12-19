# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.deepseek_v4_hc_split_sinkhorn``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.deepseek_v4_hc_split_sinkhorn import kernels
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_split_sinkhorn.kernels import (
    covers,
)
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], hc_mult: int, sinkhorn_iters: int, eps: float
) -> list[torch.Tensor]:
    return list(kernels.forward(*primals, sinkhorn_iters, eps))


def _forward_fake(
    primals: list[torch.Tensor], hc_mult: int, sinkhorn_iters: int, eps: float
) -> list[torch.Tensor]:
    mixes_TC = primals[0]
    t = mixes_TC.shape[0]
    return [
        mixes_TC.new_empty(t, hc_mult),
        mixes_TC.new_empty(t, hc_mult),
        mixes_TC.new_empty(t, hc_mult, hc_mult),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> list[torch.Tensor]:
    """The gradients of ``mixes``, ``hc_scale`` and ``hc_base``."""
    grads = [g.contiguous() for g in tangents]
    return list(kernels.backward(*grads, *primals, sinkhorn_iters, eps))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


_OP = TritonOp(
    "deepseek_v4_hc_split_sinkhorn",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=3,
    grads=(0, 1, 2),
)


def deepseek_v4_hc_split_sinkhorn(
    mixes_TC: torch.Tensor,
    hc_scale_3: torch.Tensor,
    hc_base_C: torch.Tensor,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pre, post, comb)``, as native's; raises ``ValueError`` for inputs
    the kernels don't take (``covers``)."""
    scalars = dict(hc_mult=hc_mult, sinkhorn_iters=sinkhorn_iters, eps=eps)
    if not covers(mixes_TC, hc_scale_3, hc_base_C, **scalars):
        raise ValueError(
            "triton deepseek_v4_hc_split_sinkhorn doesn't cover these inputs: "
            "it takes contiguous fp32 mixes [T, 24], hc_scale [3] and hc_base "
            f"[24] with hc_mult 4, sinkhorn_iters >= 1 and 1 <= T <= {kernels.MAX_T}"
        )
    pre, post, comb = _OP(mixes_TC, hc_scale_3, hc_base_C, **scalars)
    return pre, post, comb
