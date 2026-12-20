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
    if not all(g.is_contiguous() for g in tangents):
        # Native's products with the tangents take a layout from their
        # strides, which can change their sums' order: run native's backward
        # ops (bitwise with native).
        return _native_backward(*tangents, *primals, sinkhorn_iters, eps)
    return list(kernels.backward(*tangents, *primals, sinkhorn_iters, eps))


def _native_backward(
    grad_pre: torch.Tensor,
    grad_post: torch.Tensor,
    grad_comb: torch.Tensor,
    mixes_TC: torch.Tensor,
    hc_scale_3: torch.Tensor,
    hc_base_C: torch.Tensor,
    sinkhorn_iters: int,
    eps: float,
) -> list[torch.Tensor]:
    """Eager autograd's backward of the native reference, op for op: it
    recomputes the forward's intermediates, then runs each op's derivative
    formula in reverse, with the engine's sums over broadcast dims and its
    accumulation of a tensor's two gradients in place on the first."""
    m, c = kernels.M, kernels.C
    pre_in, post_in, comb_in = mixes_TC.split([m, m, m * m], dim=-1)
    comb_in = comb_in.unflatten(-1, (m, m))
    s_pre, s_post, s_comb = hc_scale_3[0], hc_scale_3[1], hc_scale_3[2]
    sig_pre = torch.sigmoid(pre_in * s_pre + hc_base_C[:m].view(1, m))
    sig_post = torch.sigmoid(post_in * s_post + hc_base_C[m : 2 * m].view(1, m))
    softmax = torch.softmax(comb_in * s_comb + hc_base_C[2 * m :].view(1, m, m), -1)
    # comb = num / (num.sum(dim) + eps), first over columns, then rows and
    # columns for each further iteration.
    steps = []
    num = softmax + eps
    for dim in [-2] + [-1, -2] * (sinkhorn_iters - 1):
        den = num.sum(dim=dim, keepdim=True) + eps
        steps.append((num, den, dim))
        num = num / den
    g = grad_comb
    for num, den, dim in reversed(steps):
        grad_den = (-g * ((num / den) / den)).sum(dim=dim, keepdim=True)
        g = (g / den).add_(grad_den.expand(num.shape))
    g_comb = torch.ops.aten._softmax_backward_data(g, softmax, -1, torch.float32)
    g_pre = torch.ops.aten.sigmoid_backward(grad_pre, sig_pre)
    g_post = torch.ops.aten.sigmoid_backward(grad_post * 2, sig_post)
    t = mixes_TC.shape[0]
    grad_mixes = torch.cat(
        [g_pre * s_pre, g_post * s_post, (g_comb * s_comb).reshape(t, m * m)], dim=-1
    )
    select = torch.ops.aten.select_backward
    grad_scale = (
        select((g_pre * pre_in).sum(), [3], 0, 0)
        + select((g_post * post_in).sum(), [3], 0, 1)
        + select((g_comb * comb_in).sum(), [3], 0, 2)
    )
    slice_ = torch.ops.aten.slice_backward
    grad_base = (
        slice_(g_pre.sum(0, keepdim=True).reshape(m), [c], 0, 0, m, 1)
        + slice_(g_post.sum(0, keepdim=True).reshape(m), [c], 0, m, 2 * m, 1)
        + slice_(g_comb.sum(0, keepdim=True).reshape(m * m), [c], 0, 2 * m, c, 1)
    )
    return [g.contiguous() for g in (grad_mixes, grad_scale, grad_base)]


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
    # The backward recomputes the forward from the inputs: it reads none of
    # pre, post and comb.
    saved_results=(),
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
            "it takes contiguous CUDA fp32 mixes [T, 24], hc_scale [3] and hc_base "
            f"[24] with hc_mult 4, sinkhorn_iters >= 1 and 1 <= T <= {kernels.MAX_T}"
        )
    pre, post, comb = _OP(mixes_TC, hc_scale_3, hc_base_C, **scalars)
    return pre, post, comb
