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
- the weight gradient sums the same bf16 product native forms,
  ``grad_scaled * x``, over rows in the order of its ``sum_to_size(weight)``,
  ATen's column sum (``kernels/triton/column_sum_order.py``): fp32 partials
  per CTA of ATen's grid, combined in fp32 per row piece, cast to bf16 once.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    combine_partials,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
)

_VEC = 8  # bf16 elements per 16-byte vector
# The weight gradient's column sum: columns per program and warps.
_COLUMNS = 512
_COLUMN_WARPS = 8


@triton.jit
def _scaled(x, w, gain_center):
    # bf16((bf16(w + gain_center)) * x), as native's two elementwise kernels
    ws = (w.to(tl.float32) + gain_center).to(tl.bfloat16)
    return ws, (ws.to(tl.float32) * x.to(tl.float32)).to(tl.bfloat16)


@TritonLauncher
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
        # Kept in bf16 (exact) for the second pass: half the registers.
        blocks = blocks + (scaled,)
        scaled = scaled.to(tl.float32)
        s = fma_chain(scaled, scaled, s, BM, L, 8)
    total = row_sum(s, BM, L)
    rstd = rsqrt_approx_ftz(tl.math.div_rn(total, tl.full([BM], D, tl.float32)) + eps)
    tl.store(RSTD + rows, rstd, mask=row_mask)
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        out = blocks[k].to(tl.float32) * rstd[:, None, None]
        tl.store(
            OUT + rows[:, None, None] * D + col, out.to(OUT.dtype.element_ty), mask=mask
        )


@TritonLauncher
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


@TritonLauncher
@triton.jit
def _weight_grad_partial_kernel(
    PROD,
    PART,
    T,
    stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's sum of PROD (bf16 [T, D]) over T: warp y adds rows
    # y + z * BH + (4 j + i) * stride into its accumulator i, from +0. A
    # masked row loads 0, and +0 leaves an accumulator unchanged.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r = start + 4 * j * stride
        p = PROD + r.to(tl.int64)[:, None] * D + cols[None, :]
        m = cmask[None, :]
        p0 = tl.load(p, mask=(r < T)[:, None] & m, other=0.0)
        p1 = tl.load(p + stride * D, mask=(r + stride < T)[:, None] & m, other=0.0)
        p2 = tl.load(
            p + 2 * stride * D, mask=(r + 2 * stride < T)[:, None] & m, other=0.0
        )
        p3 = tl.load(
            p + 3 * stride * D, mask=(r + 3 * stride < T)[:, None] & m, other=0.0
        )
        a0 += p0.to(tl.float32)
        a1 += p1.to(tl.float32)
        a2 += p2.to(tl.float32)
        a3 += p3.to(tl.float32)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@TritonLauncher
@triton.jit
def _weight_grad_final_kernel(
    PART,
    SUMS,
    GRAD_W,
    ctas,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # The last row piece's combine, added to the earlier pieces' fp32 sums
    # with ACCUMULATE, then cast to bf16 once, as ATen's sum does.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < D
    s = combine_partials(PART, ctas, cols, cmask, part_strides, BH, CB, 16)
    if ACCUMULATE:
        s = tl.load(SUMS + cols, mask=cmask, other=0.0) + s
    tl.store(GRAD_W + cols, s.to(GRAD_W.dtype.element_ty), mask=cmask)


def _weight_grad(prod_TD, weight_D):
    """``prod_TD.sum_to_size(weight_D.shape)`` (bf16 ``[T, D]``) in ATen's
    order: per row piece, fp32 partials, combined in fp32; the last piece's
    combine casts to bf16."""
    t, d = prod_TD.shape
    if t == 0:
        # The sum over no rows (the rank's routed experts got no tokens): +0,
        # as ATen's sum_to_size gives.
        return torch.zeros_like(weight_D)
    dev = prod_TD.device
    grad_w = torch.empty_like(weight_D)
    pieces = row_pieces(t, d, element_size=2)
    sums = torch.empty(1, d, device=dev, dtype=torch.float32)
    for k, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, d, dev)
        part = partials(1, d, height, ctas, dev)
        _weight_grad_partial_kernel[(cdiv(d, _COLUMNS), ctas)](
            prod_TD[row0 : row0 + n],
            part,
            n,
            stride,
            part.stride(),
            D=d,
            BH=height,
            CB=_COLUMNS,
            num_warps=_COLUMN_WARPS,
            enable_fp_fusion=False,
        )
        if k < len(pieces) - 1:
            combine(part, sums, ctas, accumulate=k > 0)
            continue
        cb = min(next_power_of_2(d), max(1, 32 // height), 128)
        _weight_grad_final_kernel[(cdiv(d, cb),)](
            part,
            sums,
            grad_w,
            ctas,
            part.stride(),
            D=d,
            BH=height,
            CB=cb,
            ACCUMULATE=k > 0,
            num_warps=max(1, min(16, height * cb // 32)),
            enable_fp_fusion=False,
        )
    return grad_w


def covers(x_TD, weight_D) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 x [T, D] (any
    T, zero included), 16-byte aligned (native's RMSNorm takes another path
    otherwise), and weight [D], with D a multiple of 8 up to 16384."""
    return (
        x_TD.dtype == torch.bfloat16
        and weight_D.dtype == torch.bfloat16
        and x_TD.dim() == 2
        and weight_D.shape == (x_TD.shape[1],)
        and x_TD.shape[1] % _VEC == 0
        and x_TD.shape[1] <= 16384
        and x_TD.is_contiguous()
        and weight_D.is_contiguous()
        and x_TD.storage_offset() % _VEC == 0
    )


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
    # Launch shape only (the arithmetic order doesn't depend on it), tuned at
    # D = 4096 and 8192 on GB300: 64 lanes per program up to 64 lanes per
    # row; from 128, two rows in 4 warps.
    bm = rows_per_program or (max(1, 64 // lanes) if lanes <= 64 else 2)
    _forward_kernel[(cdiv(t, bm),)](
        x_TD,
        weight_D,
        out,
        rstd,
        gain_center,
        eps,
        t,
        D=d,
        L=lanes,
        K=cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=num_warps or max(1, min(4, bm * lanes // 32)),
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
    _backward_kernel[(cdiv(t, bm),)](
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
        K=cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=num_warps or max(1, bm * lanes // 32),
        enable_fp_fusion=False,
    )
    # The same bf16 product native's autograd forms, summed in the order of
    # its sum_to_size.
    return grad_x, _weight_grad(prod, weight_D)
