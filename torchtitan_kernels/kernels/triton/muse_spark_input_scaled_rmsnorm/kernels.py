# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``muse_spark_input_scaled_rmsnorm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) runs ``scaled = (weight + gain_center) * x`` as two bf16
elementwise kernels, torch's native CuTe-DSL RMSNorm (torch._native) on
``scaled`` without a weight, and in backward that RMSNorm's input gradient,
``grad_x = grad_scaled * (weight + gain_center)`` and
``grad_weight = (grad_scaled * x).sum_to_size(weight)`` (ATen's reduction over
rows). These kernels do the elementwise work and the norm in one pass per
direction and reproduce the norm's arithmetic order exactly
(``kernels/triton/rmsnorm_order.py``, 8 bf16 per vector):

- the fma chains run over (scaled, scaled) forward and (scaled * rstd, grad)
  backward;
- forward ``out = bf16(scaled * rstd)``; backward ``mean = div.rn(s, D)`` and
  ``grad_scaled = bf16(fma(-(scaled * rstd), mean, grad) * rstd)`` (the norm
  folds that multiply into the subtraction when it has no weight);
- the weight gradient is ``(grad_scaled * x).sum_to_size(weight)`` on the same
  bf16 product native forms, so ATen sums it in native's order at every T.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
)

_VEC = 8  # bf16 elements per 16-byte vector


@triton.jit
def _scaled(x, w, gain_center):
    # bf16((bf16(w + gain_center)) * x), as native's two elementwise kernels
    ws = (w.to(tl.float32) + gain_center).to(tl.bfloat16)
    return ws, (ws.to(tl.float32) * x.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _forward_kernel(
    X,
    W,
    OUT,
    RSTD,
    gain_center,
    eps,
    T,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < T
    lane = tl.arange(0, L)
    e = tl.arange(0, 8)
    s = tl.zeros([BM, L], tl.float32)
    blocks = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        x = tl.load(X + rows[:, None, None] * D + col, mask=mask, other=0.0)
        w = tl.load(W + col, mask=col < D, other=0.0)
        _, scaled = _scaled(x, w, gain_center)
        scaled = scaled.to(tl.float32)
        blocks = blocks + (scaled,)
        s = fma_chain(scaled, scaled, s, BM, L, 8)
    total = row_sum(s, BM, L)
    rstd = rsqrt_approx_ftz(tl.math.div_rn(total, tl.full([BM], D, tl.float32)) + eps)
    tl.store(RSTD + rows, rstd, mask=row_mask)
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        out = blocks[k] * rstd[:, None, None]
        tl.store(
            OUT + rows[:, None, None] * D + col, out.to(OUT.dtype.element_ty), mask=mask
        )


@triton.jit
def _backward_kernel(
    GRAD,
    X,
    W,
    RSTD,
    GRAD_X,
    PROD,
    gain_center,
    T,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < T
    rstd = tl.load(RSTD + rows, mask=row_mask, other=0.0)
    r3 = rstd[:, None, None]
    lane = tl.arange(0, L)
    e = tl.arange(0, 8)
    s = tl.zeros([BM, L], tl.float32)
    xs = ()
    gs = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        offs = rows[:, None, None] * D + col
        x = tl.load(X + offs, mask=mask, other=0.0)
        g = tl.load(GRAD + offs, mask=mask, other=0.0)
        w = tl.load(W + col, mask=col < D, other=0.0)
        _, scaled = _scaled(x, w, gain_center)
        xs = xs + (x,)
        gs = gs + (g,)
        s = fma_chain(scaled.to(tl.float32) * r3, g.to(tl.float32), s, BM, L, 8)
    mean = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], D, tl.float32))[
        :, None, None
    ]
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        offs = rows[:, None, None] * D + col
        x = xs[k]
        w = tl.load(W + col, mask=col < D, other=0.0)
        ws, scaled = _scaled(x, w, gain_center)
        xh = scaled.to(tl.float32) * r3
        grad_scaled = (tl.fma(-xh, mean, gs[k].to(tl.float32)) * r3).to(tl.bfloat16)
        gsf = grad_scaled.to(tl.float32)
        tl.store(
            GRAD_X + offs,
            (gsf * ws.to(tl.float32)).to(GRAD_X.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            PROD + offs, (gsf * x.to(tl.float32)).to(PROD.dtype.element_ty), mask=mask
        )


def check_inputs(x_TD, weight_D):
    """Raise ValueError for inputs these kernels don't cover."""
    if x_TD.dtype != torch.bfloat16 or weight_D.dtype != torch.bfloat16:
        raise ValueError(
            "triton muse_spark_input_scaled_rmsnorm takes bf16 x and weight"
        )
    if x_TD.dim() != 2 or weight_D.shape != (x_TD.shape[1],):
        raise ValueError("expected x [T, D] and weight [D]")
    d = x_TD.shape[1]
    if d % _VEC or d > 16384:
        raise ValueError(f"D = {d}: needs a multiple of {_VEC}, at most 16384")
    if not (x_TD.is_contiguous() and weight_D.is_contiguous()):
        raise ValueError("expected contiguous x and weight")


def forward(
    x_TD,
    weight_D,
    *,
    gain_center: float,
    eps: float,
    rows_per_program=None,
    num_warps=None,
):
    """``(out_TD, rstd_T)``: ``rms_norm((weight + gain_center) * x)`` and the
    per-row rstd that ``backward`` takes."""
    t, d = x_TD.shape
    out = torch.empty_like(x_TD)
    rstd = torch.empty(t, device=x_TD.device, dtype=torch.float32)
    lanes = forward_lanes(d)
    # Launch shape only (the arithmetic order doesn't depend on it): one row
    # per program from 64 lanes, tuned at D = 4096 and 8192 on GB300.
    bm = rows_per_program or max(1, 64 // lanes)
    _forward_kernel[(triton.cdiv(t, bm),)](
        x_TD,
        weight_D,
        out,
        rstd,
        gain_center,
        eps,
        t,
        D=d,
        L=lanes,
        K=triton.cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=num_warps or max(1, bm * lanes // 32),
        enable_fp_fusion=False,
    )
    return out, rstd


def backward(
    grad_TD,
    x_TD,
    weight_D,
    rstd_T,
    *,
    gain_center: float,
    rows_per_program=None,
    num_warps=None,
):
    """``(grad_x_TD, grad_weight_D)`` for ``forward``'s output gradient."""
    t, d = x_TD.shape
    grad_x = torch.empty_like(x_TD)
    prod = torch.empty_like(x_TD)
    lanes = backward_lanes(d, 2)
    bm = rows_per_program or max(1, 64 // lanes)
    _backward_kernel[(triton.cdiv(t, bm),)](
        grad_TD,
        x_TD,
        weight_D,
        rstd_T,
        grad_x,
        prod,
        gain_center,
        t,
        D=d,
        L=lanes,
        K=triton.cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=num_warps or max(1, bm * lanes // 32),
        enable_fp_fusion=False,
    )
    # The same bf16 product native's autograd forms, reduced by the same call.
    return grad_x, prod.sum_to_size(weight_D.shape)
