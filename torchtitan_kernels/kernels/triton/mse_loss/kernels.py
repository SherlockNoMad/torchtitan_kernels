# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``mse_loss`` that match its native reference bit for
bit on the validated environment below.

Native upcasts both inputs to fp32, writes the squared errors
``(a - b) * (a - b)`` (``mse_kernel``) and sums all N of them to one value
(``.sum()``, ATen's ``Reduce.cuh``). For a contiguous fp32 operand of N >=
2048 values (a multiple of 4), ATen's configuration (``setReduceConfig``)
depends only on N and the GPU: CTAs of 512 threads, in the order
``kernels/triton/full_sum_order.py`` states.

These kernels compute the squared errors from the bf16 inputs where they
sum them: program z is CTA z and visits its vectors as 2048-value blocks
``z, z + ctas, ...`` (thread x's vector is the block's x-th); a second
kernel adds the CTAs' sums. The backward is ATen's ``mse_loss_backward``
and the cast: ``bf16(((a - b) * 2) * grad)``. No fma contraction.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The CTA count follows N and the SM count; other torch
builds or GPUs can change the order.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher
from torchtitan_kernels.kernels.triton.full_sum_order import (
    combine,
    config,
    cta_sum,
    MAX_VALUES,
)

_BLOCKS_IN_FLIGHT = 4  # a CTA's steps unrolled, for loads in flight
# Launch shapes only (tuned on GB300): a program computes its CTA's 512
# threads in ATen's order with any number of warps.
_SUM_WARPS = 8
_COMBINE_WARPS = 1
_BACKWARD_BLOCK = 2048
_BACKWARD_WARPS = 4
_OPTIONS = dict(enable_fp_fusion=False)


@TritonLauncher
@triton.jit
def _sum_kernel(PRED, LABELS, OUT, N, ctas, UNROLL: tl.constexpr):
    # CTA z's sum of the squared errors.
    z = tl.program_id(0)
    offs = tl.arange(0, 4 * 512)
    acc = tl.zeros([4 * 512], tl.float32)
    for b in tl.range(z, tl.cdiv(N, 4 * 512), ctas, loop_unroll_factor=UNROLL):
        e = b.to(tl.int64) * (4 * 512) + offs
        m = e < N
        # masked values are 0: a +0 leaves an accumulator unchanged; each
        # value is read once, so its line goes first
        p = tl.load(PRED + e, mask=m, other=0.0, eviction_policy="evict_first")
        q = tl.load(LABELS + e, mask=m, other=0.0, eviction_policy="evict_first")
        d = p.to(tl.float32) - q.to(tl.float32)
        acc += d * d
    total = cta_sum(acc, 512)
    tl.store(OUT + z + tl.arange(0, 1), total)


@TritonLauncher
@triton.jit
def _combine_kernel(PART, OUT, ctas):
    # The last CTA's sum of the CTAs' (a separate launch: plain loads).
    tl.store(OUT + tl.arange(0, 1), combine(PART, ctas, 512, ""))


@TritonLauncher
@triton.jit
def _backward_kernel(GRAD, PRED, LABELS, GRAD_PRED, N, BLOCK: tl.constexpr):
    e = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = e < N
    p = tl.load(PRED + e, mask=m, other=0.0, eviction_policy="evict_first")
    q = tl.load(LABELS + e, mask=m, other=0.0, eviction_policy="evict_first")
    d = p.to(tl.float32) - q.to(tl.float32)
    g = (d * 2.0) * tl.load(GRAD)
    tl.store(GRAD_PRED + e, g.to(GRAD_PRED.dtype.element_ty), mask=m)


def covers(pred_BLC, labels_BLC) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``pred_BLC``
    and ``labels_BLC`` of one shape, with N elements a multiple of 4 from
    2048 to 2^29 (ATen's order for N >= 2048 in 32-bit indexing)."""
    n = pred_BLC.numel()
    return (
        pred_BLC.dtype == torch.bfloat16
        and labels_BLC.dtype == torch.bfloat16
        and labels_BLC.shape == pred_BLC.shape
        and n % 4 == 0
        and 2048 <= n <= MAX_VALUES
        and pred_BLC.is_contiguous()
        and labels_BLC.is_contiguous()
    )


def forward(pred_BLC, labels_BLC):
    """The summed squared error, an fp32 scalar."""
    n = pred_BLC.numel()
    ctas = config(n, pred_BLC.device).ctas
    loss = pred_BLC.new_empty((), dtype=torch.float32)
    part = loss if ctas == 1 else pred_BLC.new_empty(ctas, dtype=torch.float32)
    _sum_kernel[(ctas,)](
        pred_BLC,
        labels_BLC,
        part,
        n,
        ctas,
        UNROLL=_BLOCKS_IN_FLIGHT,
        num_warps=_SUM_WARPS,
        **_OPTIONS,
    )
    if ctas > 1:
        _combine_kernel[(1,)](part, loss, ctas, num_warps=_COMBINE_WARPS, **_OPTIONS)
    return loss


def backward(grad, pred_BLC, labels_BLC):
    """``pred_BLC``'s gradient for the loss's gradient ``grad`` (fp32
    scalar)."""
    n = pred_BLC.numel()
    grad_pred = torch.empty_like(pred_BLC)
    _backward_kernel[(cdiv(n, _BACKWARD_BLOCK),)](
        grad,
        pred_BLC,
        labels_BLC,
        grad_pred,
        n,
        BLOCK=_BACKWARD_BLOCK,
        num_warps=_BACKWARD_WARPS,
        **_OPTIONS,
    )
    return grad_pred
