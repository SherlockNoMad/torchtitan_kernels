# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.deepseek_v4_hc_pre_mixes``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch
import torch.nn.functional as F

from torchtitan_kernels.kernels.triton.deepseek_v4_hc_pre_mixes import kernels
from torchtitan_kernels.kernels.triton.deepseek_v4_hc_pre_mixes.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], norm_eps: float) -> list[torch.Tensor]:
    """``mixes_TC``, then ``r_T1`` (each row's RMS factor) for the backward."""
    x, logits_TC = primals
    return list(kernels.forward(x, logits_TC, eps=norm_eps))


def _forward_fake(primals: list[torch.Tensor], norm_eps: float) -> list[torch.Tensor]:
    x, logits_TC = primals
    return [torch.empty_like(logits_TC), x.new_empty(x.shape[0], 1)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    norm_eps: float,
) -> list[torch.Tensor]:
    """``x``'s gradient term through the RMS factor (the square's), then the
    GEMM output's gradient."""
    x, logits_TC = primals
    (r_T1,) = results
    (grad_TC,) = tangents
    # The product's backward, native's ops: the GEMM output's gradient, and
    # r's, summed onto r's shape (autograd's sum_to_size).
    grad_logits_TC = grad_TC * r_T1
    grad_r_T1 = (grad_TC * logits_TC).sum(-1, keepdim=True)
    return [kernels.backward(grad_r_T1, x, r_T1), grad_logits_TC]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    norm_eps: float,
) -> list[torch.Tensor]:
    x, logits_TC = primals
    return [torch.empty_like(x), torch.empty_like(tangents[0])]


# The ops after native's GEMM: x and the GEMM's output in, mixes out (native's
# square, mean, + eps, rsqrt and product), forward and backward.
_OP = TritonOp(
    "deepseek_v4_hc_pre_mixes",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    # x, the GEMM's output and r_T1, which native's square and product save.
    saved_primals=(0, 1),
    saved_results=(1,),
)


def deepseek_v4_hc_pre_mixes(
    x: torch.Tensor, hc_fn: torch.Tensor, *, norm_eps: float
) -> torch.Tensor:
    """``F.linear(x, hc_fn) * rsqrt(mean(x * x, -1, keepdim=True) + norm_eps)``
    with native's GEMM; raises ``ValueError`` for inputs the kernels don't take
    (``covers``)."""
    if not covers(x, hc_fn):
        raise ValueError(
            "triton deepseek_v4_hc_pre_mixes takes a contiguous, 16-byte aligned "
            "fp32 CUDA x [T, F] with T >= 16 and F a multiple of 4 from 128 to "
            f"{kernels.MAX_ROW_LEN}, and an fp32 hc_fn [C, F] on its device"
        )
    # The op reads x through a view taken before the GEMM, as native's square
    # reads x before it: autograd then runs the GEMM's backward first, and x's
    # two gradient terms reach it in native's order, the GEMM's, then the
    # square's (through the view).
    x_view = x.view_as(x)
    # Native's GEMM, the same call: the same cuBLAS kernel and bits, and its
    # backward is native's.
    logits_TC = F.linear(x, hc_fn)
    (mixes_TC,) = _OP(x_view, logits_TC, norm_eps=float(norm_eps))
    return mixes_TC
