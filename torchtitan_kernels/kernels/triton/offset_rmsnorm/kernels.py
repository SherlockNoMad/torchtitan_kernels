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
  backward, then writes the output. At D = 128 and 256 the row stays in
  registers between the two (``_forward_small_kernel``); wider rows are read
  twice (``_forward_kernel``, the second read from cache).
- backward at D = 128 and 256 (``_backward_small_kernel``): one pass in the
  column-sum order of ``kernels/triton/column_sum_order.py``. Each program
  is one of ATen's CTAs and owns whole rows: per step it takes the rows of
  its four accumulators, adds each row's ``fl(g * xf)`` in ATen's row order,
  writes the input gradients and adds the weight's products, so x and dy are
  read once from DRAM.
- backward at D = 5120, and at D = 3072 below 16384 rows (faster there): a
  row pass adds ``fl(g * xf)`` in the same order and writes each row's
  ``c``; a pass in the column-sum order writes the input gradient of the rows
  it visits and sums the weight's products.
- backward at other D (``_backward_chain_kernel``): also one pass, with one
  program per accumulator of ATen's column sum (CTA z, warp y, accumulator
  i), visiting its rows in order with the next row's loads in flight. A row
  is held in ATen's row layout (each lane's columns, chunk by chunk, within
  the thread), so the row sum is in-thread cumsums (Triton 3.9 runs them in
  order; the bitwise tests guard this) plus the lane trees, and the
  accumulator for the whole row stays in registers; ``_fold_kernel`` then
  adds each CTA's accumulators as ``store_partials`` does.
- both backwards end with ``_combine``, the column-sum module's last step
  (the same order) with a software-pipelined launch.

No op contracts into an fma (``enable_fp_fusion=False``); rsqrt is
libdevice's, as ATen's, compiled without flushing denormals
(``enable_reflect_ftz=False``).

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

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher
from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    partials,
    row_pieces,
    store_partials,
    warp_tree,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree

# Launch shapes, tuned on GB300; they don't change the bits.
# D = 128 and 256: the backward is one pass over whole rows (warps by D).
FUSED_WARPS = {128: 4, 256: 8}
# The backward's chain kernel at wider D: at most this many chunks of a row
# per group (warp) by default, and (groups, keep 1 + w in registers) by D
# where it differs.
CHAIN_CHUNKS = 8
CHAIN_LAUNCH = {2560: (2, False)}
# The two-pass backward is as fast or faster at these D below these row
# counts (None: at every row count; measured at 4k to 256k rows).
TWO_PASS_BELOW = {3072: 16384, 5120: None}
# Columns per program and warps of the weight gradient's fold kernel.
FOLD_COLUMNS = 128
FOLD_WARPS = 4
COLUMNS = 128  # columns per program of the two-pass column pass (at most D)
COLUMN_WARPS = 2
# (columns per program, loads of 4 per stage, stages) of the dW combine.
FINAL_LAUNCH = (2, 8, 4)
FUSED_STAGES = 4
# (rows per program, warps) of the forward at D = 128 and 256.
SMALL_FORWARD_LAUNCH = {128: (16, 4), 256: (16, 4)}
# From this D the forward keeps x in L2 for its second read and streams the
# output past it.
_CACHE_HINTS_FROM = 2048
# No fma contraction, and libdevice's rsqrt without flushing denormals: with
# eps = 0, a row below about 1e-19 has a denormal mean, whose rsqrt native
# keeps finite.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


# (rows per program, warps, steps unrolled per loop iteration) of the forward
# and of the two-pass backward's row pass, by lanes per row.
FORWARD_LAUNCH = {32: (4, 4, 4), 512: (1, 8, 4)}
BACKWARD_LAUNCH = {32: (8, 8, 4), 512: (1, 8, 4)}


# The forward's (rows per program, warps, unroll) by D where it differs.
FORWARD_LAUNCH_BY_D = {
    1024: (4, 4, 4),
    2048: (2, 4, 4),
    2560: (4, 4, 4),
    3072: (2, 4, 4),
    4096: (1, 2, 4),
    5120: (2, 4, 8),
    8192: (1, 8, 2),
}


def _row_launch(launch, lanes: int, d: int, by_d=None) -> tuple[int, int, int]:
    rows, warps, unroll = (by_d or {}).get(d) or launch[lanes]
    steps = cdiv(d, 4 * lanes)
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
def _row_offsets(rows, H: tl.constexpr, stride_t, stride_h):
    # x's row (t, h) = rows // H, rows % H, at x's strides; H = 0 when
    # stride_t = H * stride_h (rows evenly spaced, no division)
    r = rows.to(tl.int64)
    if H == 0:
        return r * stride_h
    else:
        return (r // H) * stride_t + (r % H) * stride_h


@TritonLauncher
@triton.jit
def _forward_small_kernel(
    X,
    W,
    Y,
    RSTD,
    R,
    H: tl.constexpr,
    stride_t,
    stride_h,
    factor,
    eps,
    D: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    NC: tl.constexpr,
):
    # D = 128 or 256 (one or two chunks of 4 L = 128 columns): each row is
    # read once; its squares are added by chunks onto +0 in ATen's row order
    # and the chunks stay in registers for the output.
    tl.static_assert(4 * L == 128 and D == NC * 128, "D = 128 or 256")
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < R
    mask = rmask[:, None]
    x_row = _row_offsets(rows, H, stride_t, stride_h)[:, None]
    y_row = rows.to(tl.int64)[:, None] * D
    step = tl.arange(0, 128)
    x0 = tl.load(X + x_row + step[None, :], mask=mask, other=0.0).to(tl.float32)
    acc = tl.zeros([BM, 128], tl.float32)
    acc += x0 * x0
    if NC == 2:
        x1 = tl.load(X + x_row + (step + 128)[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        acc += x1 * x1
    rstd = libdevice.rsqrt(_row_sum(acc, BM, L) * factor + eps)
    tl.store(RSTD + rows, rstd, mask=rmask)
    r = rstd[:, None]
    w10 = 1.0 + tl.load(W + step).to(tl.float32)
    tl.store(
        Y + y_row + step[None, :],
        (w10[None, :] * (x0 * r)).to(Y.dtype.element_ty),
        mask=mask,
    )
    if NC == 2:
        w11 = 1.0 + tl.load(W + 128 + step).to(tl.float32)
        tl.store(
            Y + y_row + (step + 128)[None, :],
            (w11[None, :] * (x1 * r)).to(Y.dtype.element_ty),
            mask=mask,
        )


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    W,
    Y,
    RSTD,
    R,
    H: tl.constexpr,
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


@TritonLauncher
@triton.jit
def _backward_row_kernel(
    DY,
    X,
    W,
    RSTD,
    C,
    R,
    H: tl.constexpr,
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
def _load_row(
    DY, X, RSTD, C, g, end, cols, cmask, H: tl.constexpr, stride_t, stride_h, D
):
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


@TritonLauncher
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
    H: tl.constexpr,
    stride_t,
    stride_h,
    stride,
    part_strides,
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
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@TritonLauncher
@triton.jit
def _backward_small_kernel(
    DY,
    X,
    W,
    RSTD,
    DX,
    PART,
    row0,
    n,
    H: tl.constexpr,
    stride_t,
    stride_h,
    stride,
    part_strides,
    inv_d,
    D: tl.constexpr,
    L: tl.constexpr,
    BH: tl.constexpr,
    NC: tl.constexpr,
    STAGES: tl.constexpr,
):
    # CTA z of ATen's column sum over the piece's n rows, owning whole rows
    # (D = 128 or 256: one or two chunks of 128 columns), so x and dy are
    # read once. Each step takes the four row tiles of accumulators i = 0..3
    # (rows y + z * BH + (4 j + i) * stride, y < BH) as one [4 BH, 128]
    # block per chunk; row i * BH + y of the accumulators is warp y's
    # accumulator i.
    tl.static_assert(4 * L == 128 and D == NC * 128, "D = 128 or 256")
    RB: tl.constexpr = 4 * BH
    step = tl.arange(0, 128)
    z = tl.program_id(0)
    w10 = (1.0 + tl.load(W + step).to(tl.float32))[None, :]
    if NC == 2:
        w11 = (1.0 + tl.load(W + 128 + step).to(tl.float32))[None, :]
    else:
        w11 = w10
    k = tl.arange(0, RB)
    rows = row0 + z * BH + (k % BH) + (k // BH) * stride
    end = row0 + n
    acc0 = tl.zeros([RB, 128], tl.float32)
    acc1 = tl.zeros([RB, 128], tl.float32)
    for j in tl.range(0, tl.cdiv(n, 4 * stride), num_stages=STAGES):
        g = rows + j * (4 * stride)
        m = g < end
        mask = m[:, None]
        x_row = _row_offsets(g, H, stride_t, stride_h)[:, None]
        dy_row = g.to(tl.int64)[:, None] * D
        x0 = tl.load(X + x_row + step[None, :], mask=mask, other=0.0).to(tl.float32)
        dy0 = tl.load(DY + dy_row + step[None, :], mask=mask, other=0.0).to(tl.float32)
        if NC == 2:
            x1 = tl.load(X + x_row + (step + 128)[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            dy1 = tl.load(DY + dy_row + (step + 128)[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
        rstd = tl.load(RSTD + g, mask=m, other=0.0)
        g0 = dy0 * w10
        s = tl.zeros([RB, 128], tl.float32)
        s += g0 * x0
        if NC == 2:
            g1 = dy1 * w11
            s += g1 * x1
        c = (((-0.5 * _row_sum(s, RB, L)) * ((rstd * rstd) * rstd)) * inv_d)[:, None]
        r = rstd[:, None]
        tl.store(
            DX + dy_row + step[None, :],
            (g0 * r + c * (2.0 * x0)).to(DX.dtype.element_ty),
            mask=mask,
        )
        acc0 += dy0 * (x0 * r)
        if NC == 2:
            tl.store(
                DX + dy_row + (step + 128)[None, :],
                (g1 * r + c * (2.0 * x1)).to(DX.dtype.element_ty),
                mask=mask,
            )
            acc1 += dy1 * (x1 * r)
    a = tl.reshape(
        tl.permute(tl.reshape(acc0, [2, 2, BH, 128]), (2, 3, 0, 1)), [BH, 128, 2, 2]
    )
    lo, hi = tl.split(a)  # i = 0, 2 and i = 1, 3 (i = 2 * q + p, split on p)
    a0, a2 = tl.split(lo)
    a1, a3 = tl.split(hi)
    store_partials(PART, a0, a1, a2, a3, z, step, step < D, part_strides, BH, 128)
    if NC == 2:
        a = tl.reshape(
            tl.permute(tl.reshape(acc1, [2, 2, BH, 128]), (2, 3, 0, 1)), [BH, 128, 2, 2]
        )
        lo, hi = tl.split(a)
        a0, a2 = tl.split(lo)
        a1, a3 = tl.split(hi)
        store_partials(
            PART, a0, a1, a2, a3, z, step + 128, step < 128, part_strides, BH, 128
        )


@triton.jit
def _chain_load(
    DY,
    X,
    RSTD,
    r,
    ok,
    H: tl.constexpr,
    stride_t,
    stride_h,
    col_a,
    m_a,
    col_b,
    m_b,
    D,
    NB,
):
    # Row r of x and dy at the chain kernel's columns (zeros where not ok),
    # and its rstd.
    x_row = _row_offsets(r, H, stride_t, stride_h)
    dy_row = r * D
    x_a = tl.load(X + x_row + col_a, mask=m_a & ok, other=0.0)
    dy_a = tl.load(DY + dy_row + col_a, mask=m_a & ok, other=0.0)
    if NB > 0:
        x_b = tl.load(X + x_row + col_b, mask=m_b & ok, other=0.0)
        dy_b = tl.load(DY + dy_row + col_b, mask=m_b & ok, other=0.0)
    else:
        x_b = x_a
        dy_b = dy_a
    rstd = tl.load(RSTD + r, mask=ok, other=0.0)
    return x_a, dy_a, x_b, dy_b, rstd


@triton.jit
def _segment_ends(
    v_a, c_a, v_b, c_b, seg, carry, s, NA: tl.constexpr, NB: tl.constexpr
):
    # [G, L, 4]: the ends of each group's segment of the row's accumulator
    # chains, over its pieces a then b in order (axis 0, within the thread);
    # group s's chains start from carry (+0 for the first group, so -0
    # products add as ATen's do).
    v_a = tl.where((seg == s) & (c_a == 0), carry + v_a, v_a)
    acc = tl.sum(tl.where(c_a == NA - 1, tl.cumsum(v_a, axis=0), -0.0), axis=0)
    if NB > 0:
        v_b = tl.where(c_b == 0, acc[None] + v_b, v_b)
        acc = tl.sum(tl.where(c_b == NB - 1, tl.cumsum(v_b, axis=0), -0.0), axis=0)
    return acc


@TritonLauncher
@triton.jit
def _backward_chain_kernel(
    DY,
    X,
    W,
    RSTD,
    DX,
    ACC,
    row0,
    n,
    H: tl.constexpr,
    stride_t,
    stride_h,
    stride,
    inv_d,
    D: tl.constexpr,
    L: tl.constexpr,
    G: tl.constexpr,
    NA: tl.constexpr,
    NB: tl.constexpr,
    BH: tl.constexpr,
    KEEP_W: tl.constexpr,
):
    # Program p is accumulator i of warp y of CTA z in ATen's column sum of
    # the weight's products (p = (z * BH + y) * 4 + i): it visits the piece's
    # rows y + z * BH + (4 j + i) * stride in order, writes each row's input
    # gradient and adds its products into ACC[p]. A row is held in ATen's row
    # layout: lane l holds columns 4 L c + 4 l + e (e < 4) of chunk c, group g
    # (a warp, or with L = 512 the whole row) the chunks [g S, (g + 1) S) in
    # pieces of NA and NB (S = NA + NB; the chunk axis within the thread), so
    # the row's sum is each lane's chains by in-thread cumsums, group after
    # group, then lane_chain and lane_tree. The next row's loads are issued
    # before this row's work.
    R: tl.constexpr = 4 * L
    S: tl.constexpr = NA + NB
    p = tl.program_id(0)
    i = p % 4
    y = (p // 4) % BH
    z = p // (4 * BH)
    seg = tl.arange(0, G)[None, :, None, None]
    seg3 = tl.arange(0, G)[:, None, None]
    lane = (
        tl.arange(0, L)[None, None, :, None] * 4 + tl.arange(0, 4)[None, None, None, :]
    )
    c_a = tl.arange(0, NA)[:, None, None, None]
    col_a = (seg * S + c_a) * R + lane
    m_a = col_a < D
    if NB > 0:
        c_b = tl.arange(0, NB)[:, None, None, None]
        col_b = (seg * S + NA + c_b) * R + lane
        m_b = col_b < D
    else:  # no piece b
        c_b = c_a
        col_b = col_a
        m_b = m_a
    if KEEP_W:
        w1_a = 1.0 + tl.load(W + col_a, mask=m_a, other=0.0).to(tl.float32)
        w1_b = 1.0 + tl.load(W + col_b, mask=m_b, other=0.0).to(tl.float32)
    acc_a = tl.zeros(col_a.shape, tl.float32)
    acc_b = tl.zeros(col_b.shape, tl.float32)
    first = (y + z * BH + i * stride).to(tl.int64)
    end = row0 + n
    r = row0 + first
    x_a, dy_a, x_b, dy_b, rstd = _chain_load(
        DY, X, RSTD, r, r < end, H, stride_t, stride_h, col_a, m_a, col_b, m_b, D, NB
    )
    for _ in range(0, tl.cdiv(n - first, 4 * stride)):
        rn = r + 4 * stride
        nx_a, ndy_a, nx_b, ndy_b, nrstd = _chain_load(
            DY,
            X,
            RSTD,
            rn,
            rn < end,
            H,
            stride_t,
            stride_h,
            col_a,
            m_a,
            col_b,
            m_b,
            D,
            NB,
        )
        if not KEEP_W:
            w1_a = 1.0 + tl.load(W + col_a, mask=m_a, other=0.0).to(tl.float32)
            w1_b = 1.0 + tl.load(W + col_b, mask=m_b, other=0.0).to(tl.float32)
        xf_a = x_a.to(tl.float32)
        dyf_a = dy_a.to(tl.float32)
        g_a = dyf_a * w1_a
        v_a = g_a * xf_a
        if NB > 0:
            xf_b = x_b.to(tl.float32)
            dyf_b = dy_b.to(tl.float32)
            g_b = dyf_b * w1_b
            v_b = g_b * xf_b
        else:
            v_b = v_a
        ends = _segment_ends(v_a, c_a, v_b, c_b, seg, 0.0, 0, NA, NB)
        for s in tl.static_range(1, G):
            carry = tl.sum(tl.where(seg3 == s - 1, ends, -0.0), axis=0)[None, None]
            ends = _segment_ends(v_a, c_a, v_b, c_b, seg, carry, s, NA, NB)
        row = tl.sum(tl.where(seg3 == G - 1, ends, -0.0), axis=0)
        gr = lane_tree(lane_chain(tl.reshape(row, [1, R]), 1, L, 4), 1, L)
        c = ((-0.5 * gr) * ((rstd * rstd) * rstd)) * inv_d
        dy_row = r * D
        tl.store(
            DX + dy_row + col_a,
            (g_a * rstd + c * (2.0 * xf_a)).to(DX.dtype.element_ty),
            mask=m_a,
        )
        acc_a += dyf_a * (xf_a * rstd)
        if NB > 0:
            tl.store(
                DX + dy_row + col_b,
                (g_b * rstd + c * (2.0 * xf_b)).to(DX.dtype.element_ty),
                mask=m_b,
            )
            acc_b += dyf_b * (xf_b * rstd)
        x_a, dy_a, x_b, dy_b, rstd = nx_a, ndy_a, nx_b, ndy_b, nrstd
        r = rn
    out = ACC + p.to(tl.int64) * D
    tl.store(out + col_a, acc_a, mask=m_a)
    if NB > 0:
        tl.store(out + col_b, acc_b, mask=m_b)


@TritonLauncher
@triton.jit
def _fold_kernel(
    ACC, PART, part_strides, D: tl.constexpr, BH: tl.constexpr, CB: tl.constexpr
):
    # CTA z's result for columns cols from its accumulators ACC[(z * BH + y)
    # * 4 + i] (store_partials).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    m = cmask[None, :]
    a = (
        ACC
        + ((z * BH + tl.arange(0, BH)[:, None]) * 4).to(tl.int64) * D
        + cols[None, :]
    )
    a0 = tl.load(a, mask=m, other=0.0)
    a1 = tl.load(a + D, mask=m, other=0.0)
    a2 = tl.load(a + 2 * D, mask=m, other=0.0)
    a3 = tl.load(a + 3 * D, mask=m, other=0.0)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@TritonLauncher
@triton.jit
def _final_kernel(
    PART,
    OUT,
    ctas,
    C,
    strides,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    STAGES: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # column_sum_order's last step (combine_partials) for columns cols, with
    # the CTAs' chains software-pipelined: warp y adds CTAs y, y + BH, .. in
    # order (4 per load), then warp_tree; one CTA's result is final. Plus
    # OUT's value with ACCUMULATE (a later row piece). strides: the
    # partials' .stride().
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    if ctas == 1:
        s = tl.load(PART + cols * strides[1], mask=cmask, other=0.0)
    else:
        y = tl.arange(0, BH)
        chain = tl.reshape(
            cols[None, :] * strides[1] + y[:, None] * strides[2], [BH * CB]
        )
        first = tl.reshape(tl.broadcast_to(y[:, None], [BH, CB]), [BH * CB])
        valid = tl.reshape(tl.broadcast_to(cmask[None, :], [BH, CB]), [BH * CB])
        acc = tl.zeros([BH * CB], tl.float32)
        m4 = tl.arange(0, 4)
        for kk in tl.range(
            0, tl.cdiv(tl.cdiv(ctas, BH), 4 * UNROLL), num_stages=STAGES
        ):
            for u in tl.static_range(UNROLL):
                m = (kk * UNROLL + u) * 4 + m4
                mask = valid[:, None] & (first[:, None] + m[None, :] * BH < ctas)
                x = tl.load(
                    PART + chain[:, None] + m[None, :] * strides[3],
                    mask=mask,
                    other=0.0,
                )
                even, odd = tl.split(tl.reshape(x, [BH * CB, 2, 2]))
                x0, x2 = tl.split(even)
                x1, x3 = tl.split(odd)
                acc = (((acc + x0) + x1) + x2) + x3
        s = warp_tree(tl.reshape(acc, [BH, CB]), BH, CB)
    if ACCUMULATE:
        s = tl.load(OUT + cols, mask=cmask, other=0.0) + s
    tl.store(OUT + cols, s, mask=cmask)


def _combine(part, out, ctas, *, accumulate: bool):
    """``column_sum_order.combine`` (the same order) with a launch tuned for
    long chains: ``part`` (a one-sum ``partials``) into ``out[0]``."""
    _, c, height, _ = part.shape
    cb, unroll, stages = FINAL_LAUNCH
    _final_kernel[(cdiv(c, cb),)](
        part,
        out,
        ctas,
        c,
        part.stride(),
        BH=height,
        CB=cb,
        UNROLL=unroll,
        STAGES=stages,
        ACCUMULATE=accumulate,
        num_warps=1,
        **_OPTIONS,
    )


def _layout(x):
    """``(rows, H, stride_t, stride_h)`` of ``x`` ``[T, D]`` or ``[T, H, D]``:
    rows are ``(t, h)``, at ``t * stride_t + h * stride_h``. ``H`` is 0 when
    the rows are evenly spaced (``stride_t = H * stride_h``; the kernels then
    don't divide), and a compile-time constant otherwise."""
    if x.dim() == 2:
        return x.shape[0], 0, x.stride(0), x.stride(0)
    if x.stride(0) == x.shape[1] * x.stride(1) or x.shape[0] == 1:
        return x.shape[0] * x.shape[1], 0, x.stride(0), x.stride(1)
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
    out = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=x_TD.device)
    rstd = torch.empty(num_rows, dtype=torch.float32, device=x_TD.device)
    if d in (128, 256) and lanes == 32:
        rows, warps = SMALL_FORWARD_LAUNCH[d]
        _forward_small_kernel[(cdiv(num_rows, rows),)](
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
            NC=d // 128,
            num_warps=warps,
            **_OPTIONS,
        )
        return out, rstd
    rows, warps, unroll = _row_launch(FORWARD_LAUNCH, lanes, d, FORWARD_LAUNCH_BY_D)
    _forward_kernel[(cdiv(num_rows, rows),)](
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


def _chain_layout(d: int, lanes: int) -> tuple[int, int, int, int, bool]:
    """``(G, NA, NB, num_warps, KEEP_W)`` of ``_backward_chain_kernel``: the
    row's chunks of ``4 * lanes`` columns over ``G`` groups of ``lanes``
    lanes (a warp at 32 lanes), in pieces of NA and NB chunks per group."""
    chunks = cdiv(d, 4 * lanes)
    groups, keep_w = 1, True
    if d in CHAIN_LAUNCH:
        groups, keep_w = CHAIN_LAUNCH[d]
    else:
        while cdiv(chunks, groups) > CHAIN_CHUNKS and lanes == 32:
            groups *= 2
    s = cdiv(chunks, groups)
    na = 1 << (s.bit_length() - 1)
    nb = next_power_of_2(s - na) if s > na else 0
    return groups, na, nb, groups * lanes // 32, keep_w


def backward(grad_TD, x_TD, weight_D, rstd_R):
    """``(grad_x_TD, grad_weight_D)`` for ``forward``'s output gradient
    ``grad_TD`` (contiguous, ``x_TD``'s shape)."""
    d = x_TD.shape[-1]
    dev = x_TD.device
    num_rows, num_heads, stride_t, stride_h = _layout(x_TD)
    lanes = row_sum_order.config(num_rows, d, element_size=4).lanes
    if d in (128, 256) and lanes == 32:
        return _backward_small(grad_TD, x_TD, weight_D, rstd_R, lanes)
    if d in TWO_PASS_BELOW and (
        TWO_PASS_BELOW[d] is None or num_rows < TWO_PASS_BELOW[d]
    ):
        return _backward_two_pass(grad_TD, x_TD, weight_D, rstd_R, lanes)
    groups, na, nb, warps, keep_w = _chain_layout(d, lanes)
    grad_x = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=dev)
    pieces = row_pieces(num_rows, d, element_size=4)
    # One row piece: the last step rounds into the weight's dtype as it stores.
    sums = torch.empty(
        1, d, device=dev, dtype=torch.float32 if len(pieces) > 1 else weight_D.dtype
    )
    for k, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, d, dev)
        acc = torch.empty(ctas * height * 4, d, device=dev, dtype=torch.float32)
        _backward_chain_kernel[(ctas * height * 4,)](
            grad_TD,
            x_TD,
            weight_D,
            rstd_R,
            grad_x,
            acc,
            row0,
            n,
            num_heads,
            stride_t,
            stride_h,
            stride,
            # ATen's fp32 reciprocal of D, fp32(1) / fp32(D)
            row_sum_order.mean_factor(1, d),
            D=d,
            L=lanes,
            G=groups,
            NA=na,
            NB=nb,
            BH=height,
            KEEP_W=keep_w,
            num_warps=warps,
            **_OPTIONS,
        )
        part = partials(1, d, height, ctas, dev)
        _fold_kernel[(cdiv(d, FOLD_COLUMNS), ctas)](
            acc,
            part,
            part.stride(),
            D=d,
            BH=height,
            CB=FOLD_COLUMNS,
            num_warps=FOLD_WARPS,
            **_OPTIONS,
        )
        _combine(part, sums, ctas, accumulate=k > 0)
    return grad_x, sums[0].to(weight_D.dtype)


def _backward_two_pass(grad_TD, x_TD, weight_D, rstd_R, lanes):
    """``backward`` as a row pass (each row's coefficient) and a pass in the
    column-sum order (the input gradient and the weight's sums)."""
    d = x_TD.shape[-1]
    dev = x_TD.device
    num_rows, num_heads, stride_t, stride_h = _layout(x_TD)
    rows, warps, unroll = _row_launch(BACKWARD_LAUNCH, lanes, d)
    c = torch.empty(num_rows, dtype=torch.float32, device=dev)
    _backward_row_kernel[(cdiv(num_rows, rows),)](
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
        _backward_column_kernel[(cdiv(d, columns), ctas)](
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
            part.stride(),
            D=d,
            BH=height,
            CB=columns,
            num_warps=COLUMN_WARPS,
            **_OPTIONS,
        )
        _combine(part, sums, ctas, accumulate=k > 0)
    return grad_x, sums[0].to(weight_D.dtype)


def _backward_small(grad_TD, x_TD, weight_D, rstd_R, lanes):
    """``backward`` for small D: one pass that reads x and dy once."""
    d = x_TD.shape[-1]
    dev = x_TD.device
    num_rows, num_heads, stride_t, stride_h = _layout(x_TD)
    grad_x = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=dev)
    sums = torch.empty(1, d, device=dev, dtype=torch.float32)
    for k, (row0, n) in enumerate(row_pieces(num_rows, d, element_size=4)):
        height, ctas, stride = column_sum_config(n, d, dev)
        part = partials(1, d, height, ctas, dev)
        _backward_small_kernel[(ctas,)](
            grad_TD,
            x_TD,
            weight_D,
            rstd_R,
            grad_x,
            part,
            row0,
            n,
            num_heads,
            stride_t,
            stride_h,
            stride,
            part.stride(),
            row_sum_order.mean_factor(1, d),
            D=d,
            L=lanes,
            BH=height,
            NC=d // 128,
            STAGES=FUSED_STAGES,
            num_warps=FUSED_WARPS[d],
            **_OPTIONS,
        )
        _combine(part, sums, ctas, accumulate=k > 0)
    return grad_x, sums[0].to(weight_D.dtype)
