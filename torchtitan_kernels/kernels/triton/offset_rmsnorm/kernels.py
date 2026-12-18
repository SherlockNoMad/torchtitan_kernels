# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``offset_rmsnorm`` that match its native reference bit
for bit on the validated environment below.

Native (eager) runs one ATen kernel per op in fp32: ``xf = fp32(x)``,
``fl(xf * xf)``, a mean over D (ATen's row sum times its mean factor),
``+ eps``, ``rsqrt``, ``xf * rstd``, ``fl(1 + w) * .``, and a cast back.
Its autograd runs the same ops' backward formulas, one kernel each:

- ``g = fl(dy * fl(1 + w))``, the input gradient of ``(1 + w) * xn``;
- ``gr`` = ATen's row sum of ``fl(g * xf)`` (the mul's ``sum_to_size`` onto
  rstd), then rsqrt's ``fl(fl(-0.5 * gr) * fl(fl(rstd * rstd) * rstd))``, and
  the mean's ``c = fl(. * fl(1 / D))`` (ATen divides by a scalar with its
  reciprocal);
- ``dx = bf16(fl(g * rstd) + fl(c * fl(2 * xf)))``: the mul's and pow's
  gradients of ``xf``, added;
- ``dw`` = ATen's sum over rows of ``fl(fp32(dy) * fl(xf * rstd))``, cast to
  the weight's dtype.

These kernels:

- forward: one program per block of rows adds each row's squares in ATen's
  row order (``kernels/triton/row_sum_order.py``), keeps its rstd for the
  backward, then writes the output;
- backward: a row pass adds ``fl(g * xf)`` in the same order and writes each
  row's ``c``; a pass in the column-sum order of
  ``kernels/triton/column_sum_order.py`` writes the input gradient of the
  rows it visits and sums the weight's products; the module's ``combine``
  adds the CTAs' sums.

No op contracts into an fma (``enable_fp_fusion=False``); rsqrt is
libdevice's, as ATen's.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Both sums' orders belong to ATen's
reduction (and the weight's to the GPU's SM count); other torch builds or
GPUs can change them.
"""

import torch
import triton
import triton.language as tl
from torch._prims_common import is_non_overlapping_and_dense_or_false
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree

# Launch shapes, tuned on GB300; they don't change the bits.
COLUMNS = 128  # columns per program of the column pass (at most D)
COLUMN_WARPS = 2
# From this D the forward keeps x in L2 for its second read and streams the
# output past it.
_CACHE_HINTS_FROM = 2048
_OPTIONS = dict(enable_fp_fusion=False)


# (rows per program, warps, steps unrolled per loop iteration) of the forward
# and of the backward's row pass, by lanes per row.
FORWARD_LAUNCH = {32: (4, 4, 4), 512: (1, 8, 4)}
BACKWARD_LAUNCH = {32: (8, 8, 4), 512: (1, 8, 4)}


def _row_launch(launch, lanes: int, d: int) -> tuple[int, int, int]:
    rows, warps, unroll = launch[lanes]
    steps = triton.cdiv(d, 4 * lanes)
    while steps % unroll:
        unroll //= 2
    return rows, warps, unroll


def _out_block(d: int, rows: int, warps: int) -> int:
    """Columns per step of the forward's output loop: up to about 16 elements
    per thread, a power of two that divides D where one does."""
    block = 128
    while block < d and d % (2 * block) == 0 and rows * 2 * block <= 512 * warps:
        block *= 2
    return block


@triton.jit
def _row_sum(acc, BM: tl.constexpr, L: tl.constexpr):
    # [BM, 4 L] accumulators -> [BM] row sums in ATen's order
    return lane_tree(lane_chain(acc, BM, L, 4), BM, L)


@triton.jit
def _row_offsets(rows, H, stride_t, stride_h):
    # x's row (t, h) = rows // H, rows % H, at x's strides
    r = rows.to(tl.int64)
    return (r // H) * stride_t + (r % H) * stride_h


@triton.jit
def _forward_kernel(
    X,
    W,
    Y,
    RSTD,
    R,
    H,
    stride_t,
    stride_h,
    factor,
    eps,
    D: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    U: tl.constexpr,
    OB: tl.constexpr,
    HINTS: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < R
    x_row = _row_offsets(rows, H, stride_t, stride_h)[:, None]
    STEP: tl.constexpr = 4 * L
    step = tl.arange(0, STEP)[None, :]
    acc = tl.zeros([BM, STEP], tl.float32)
    # columns past D load 0, which leaves an accumulator unchanged
    for k in range(0, tl.cdiv(D, STEP * U)):
        for u in tl.static_range(U):
            cols = (k * U + u) * STEP + step
            x = tl.load(
                X + x_row + cols,
                mask=rmask[:, None] & (cols < D),
                other=0.0,
                eviction_policy="evict_last" if HINTS else "",
            )
            x = x.to(tl.float32)
            acc += x * x
    rstd = libdevice.rsqrt(_row_sum(acc, BM, L) * factor + eps)
    tl.store(RSTD + rows, rstd, mask=rmask)
    rstd = rstd[:, None]
    y_row = rows.to(tl.int64)[:, None] * D
    block = tl.arange(0, OB)
    for k in range(0, tl.cdiv(D, OB)):
        cols = k * OB + block
        mask = rmask[:, None] & (cols < D)[None, :]
        x = tl.load(
            X + x_row + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first" if HINTS else "",
        )
        w1 = 1.0 + tl.load(W + cols, mask=cols < D, other=0.0).to(tl.float32)
        y = w1[None, :] * (x.to(tl.float32) * rstd)
        tl.store(
            Y + y_row + cols[None, :],
            y.to(Y.dtype.element_ty),
            mask=mask,
            cache_modifier=".cs" if HINTS else "",
        )


@triton.jit
def _backward_row_kernel(
    DY,
    X,
    W,
    RSTD,
    C,
    R,
    H,
    stride_t,
    stride_h,
    inv_d,
    D: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    U: tl.constexpr,
):
    # c = fl(fl(fl(-0.5 * gr) * fl(fl(rstd * rstd) * rstd)) * fl(1 / D)), with
    # gr the row sum of fl(fl(dy * fl(1 + w)) * xf) in ATen's order
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < R
    x_row = _row_offsets(rows, H, stride_t, stride_h)[:, None]
    dy_row = rows.to(tl.int64)[:, None] * D
    STEP: tl.constexpr = 4 * L
    step = tl.arange(0, STEP)
    acc = tl.zeros([BM, STEP], tl.float32)
    for k in range(0, tl.cdiv(D, STEP * U)):
        for u in tl.static_range(U):
            cols = (k * U + u) * STEP + step
            mask = rmask[:, None] & (cols < D)[None, :]
            x = tl.load(X + x_row + cols[None, :], mask=mask, other=0.0)
            dy = tl.load(DY + dy_row + cols[None, :], mask=mask, other=0.0)
            w1 = 1.0 + tl.load(W + cols, mask=cols < D, other=0.0).to(tl.float32)
            g = dy.to(tl.float32) * w1[None, :]
            acc += g * x.to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)
    grad_var = (-0.5 * _row_sum(acc, BM, L)) * ((rstd * rstd) * rstd)
    tl.store(C + rows, grad_var * inv_d, mask=rmask)


@triton.jit
def _load_row(DY, X, RSTD, C, g, end, cols, cmask, H, stride_t, stride_h, D):
    # rows g (of x's rows; those from end are masked) at columns cols
    m = g < end
    mask = m[:, None] & cmask[None, :]
    x_off = _row_offsets(g, H, stride_t, stride_h)[:, None] + cols[None, :]
    off = g.to(tl.int64)[:, None] * D + cols[None, :]
    x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + g, mask=m, other=0.0)[:, None]
    c = tl.load(C + g, mask=m, other=0.0)[:, None]
    return x, dy, rstd, c, off, mask


@triton.jit
def _input_grad(DX, x, dy, rstd, c, w1, off, mask):
    dx = (dy * w1) * rstd + c * (2.0 * x)
    tl.store(DX + off, dx.to(DX.dtype.element_ty), mask=mask)


@triton.jit
def _backward_column_kernel(
    DY,
    X,
    W,
    RSTD,
    C,
    DX,
    PART,
    row0,
    n,
    H,
    stride_t,
    stride_h,
    stride,
    ctas_per_warp,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's column sum of fl(fp32(dy) * fl(xf * rstd)) over the
    # piece's n rows (from row0): warp y visits rows y + z * BH + (4 j + i) *
    # stride, writes their input gradients, and adds each product into its
    # accumulator i. Each step loads its four row tiles before it writes any.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    w1 = (1.0 + tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32))[None, :]
    start = row0 + tl.arange(0, BH) + z * BH
    end = row0 + n
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(n, 4 * stride)):
        r = start + 4 * j * stride
        x0, dy0, s0, c0, o0, m0 = _load_row(
            DY, X, RSTD, C, r, end, cols, cmask, H, stride_t, stride_h, D
        )
        x1, dy1, s1, c1, o1, m1 = _load_row(
            DY, X, RSTD, C, r + stride, end, cols, cmask, H, stride_t, stride_h, D
        )
        x2, dy2, s2, c2, o2, m2 = _load_row(
            DY, X, RSTD, C, r + 2 * stride, end, cols, cmask, H, stride_t, stride_h, D
        )
        x3, dy3, s3, c3, o3, m3 = _load_row(
            DY, X, RSTD, C, r + 3 * stride, end, cols, cmask, H, stride_t, stride_h, D
        )
        _input_grad(DX, x0, dy0, s0, c0, w1, o0, m0)
        _input_grad(DX, x1, dy1, s1, c1, w1, o1, m1)
        _input_grad(DX, x2, dy2, s2, c2, w1, o2, m2)
        _input_grad(DX, x3, dy3, s3, c3, w1, o3, m3)
        # masked rows load 0: +0 products leave an accumulator unchanged
        a0 += dy0 * (x0 * s0)
        a1 += dy1 * (x1 * s1)
        a2 += dy2 * (x2 * s2)
        a3 += dy3 * (x3 * s3)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, D, ctas_per_warp, BH, CB)


def _layout(x):
    """``(rows, H, stride_t, stride_h)`` of ``x`` ``[T, D]`` or ``[T, H, D]``."""
    if x.dim() == 2:
        return x.shape[0], 1, x.stride(0), 0
    return x.shape[0] * x.shape[1], x.shape[1], x.stride(0), x.stride(1)


def covers(x_TD, weight_D) -> bool:
    """Whether these kernels take the inputs: bf16 ``x_TD`` ``[T, D]`` or
    ``[T, H, D]`` with unit stride over D, contiguous or not dense (so that
    native's fp32 copy is contiguous), with rows (T, or T * H) and D that
    ``row_sum_order`` models (at least 16 rows, D a multiple of 4 from 128 to
    16384), and a contiguous bf16 or fp32 ``weight_D`` ``[D]``."""
    if not (
        x_TD.dtype == torch.bfloat16
        and x_TD.dim() in (2, 3)
        and x_TD.stride(-1) == 1
        and weight_D.dtype in (torch.bfloat16, torch.float32)
        and weight_D.shape == (x_TD.shape[-1],)
        and weight_D.is_contiguous()
    ):
        return False
    if not x_TD.is_contiguous() and is_non_overlapping_and_dense_or_false(x_TD):
        return False  # native's fp32 copy keeps x's strides
    d = x_TD.shape[-1]
    return row_sum_order.config(x_TD.numel() // d, d, element_size=4) is not None


def forward(x_TD, weight_D, *, eps: float):
    """``(out_TD, rstd_R)``: the output (contiguous, ``x_TD``'s dtype) and each
    row's fp32 rstd, for the backward."""
    d = x_TD.shape[-1]
    num_rows, num_heads, stride_t, stride_h = _layout(x_TD)
    lanes = row_sum_order.config(num_rows, d, element_size=4).lanes
    rows, warps, unroll = _row_launch(FORWARD_LAUNCH, lanes, d)
    out = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=x_TD.device)
    rstd = torch.empty(num_rows, dtype=torch.float32, device=x_TD.device)
    _forward_kernel[(triton.cdiv(num_rows, rows),)](
        x_TD,
        weight_D,
        out,
        rstd,
        num_rows,
        num_heads,
        stride_t,
        stride_h,
        row_sum_order.mean_factor(num_rows, d),
        eps,
        D=d,
        L=lanes,
        BM=rows,
        U=unroll,
        OB=_out_block(d, rows, warps),
        HINTS=d >= _CACHE_HINTS_FROM,
        num_warps=warps,
        **_OPTIONS,
    )
    return out, rstd


def backward(grad_TD, x_TD, weight_D, rstd_R):
    """``(grad_x_TD, grad_weight_D)`` for ``forward``'s output gradient
    ``grad_TD`` (contiguous, ``x_TD``'s shape)."""
    d = x_TD.shape[-1]
    dev = x_TD.device
    num_rows, num_heads, stride_t, stride_h = _layout(x_TD)
    lanes = row_sum_order.config(num_rows, d, element_size=4).lanes
    rows, warps, unroll = _row_launch(BACKWARD_LAUNCH, lanes, d)
    c = torch.empty(num_rows, dtype=torch.float32, device=dev)
    _backward_row_kernel[(triton.cdiv(num_rows, rows),)](
        grad_TD,
        x_TD,
        weight_D,
        rstd_R,
        c,
        num_rows,
        num_heads,
        stride_t,
        stride_h,
        # ATen's fp32 reciprocal of D, fp32(1) / fp32(D)
        row_sum_order.mean_factor(1, d),
        D=d,
        L=lanes,
        BM=rows,
        U=unroll,
        num_warps=warps,
        **_OPTIONS,
    )
    grad_x = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=dev)
    sums = torch.empty(1, d, device=dev, dtype=torch.float32)
    columns = min(COLUMNS, d)
    for k, (row0, n) in enumerate(row_pieces(num_rows, d, element_size=4)):
        height, ctas, stride = column_sum_config(n, d, dev)
        part = partials(1, d, height, ctas, dev)
        _backward_column_kernel[(triton.cdiv(d, columns), ctas)](
            grad_TD,
            x_TD,
            weight_D,
            rstd_R,
            c,
            grad_x,
            part,
            row0,
            n,
            num_heads,
            stride_t,
            stride_h,
            stride,
            part.shape[-1],
            D=d,
            BH=height,
            CB=columns,
            num_warps=COLUMN_WARPS,
            **_OPTIONS,
        )
        combine(part, sums, ctas, accumulate=k > 0)
    return grad_x, sums[0].to(weight_D.dtype)
