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

- forward: adds each row's squares in ATen's row order
  (``kernels/triton/row_sum_order.py``), keeps its rstd for the backward
  (only where autograd records the call), then writes the output. At D =
  128 and 256 a program takes a block of rows, held in registers between
  the two: up to 131072 rows as 16-byte vectors, two lanes' columns per
  thread, with x and the weight loaded at once (``_forward_block_kernel``),
  above in ATen's lanes (``_forward_small_kernel``). Wider rows, few of them
  (an RL generator's decode and prefill): one program per row loads x and
  the weight at once and writes the output from its registers; its
  squares' chains go through shared memory as in ``_backward_kernel``
  (``_forward_row_kernel``, 32 lanes) or are in-thread in ATen's lane
  layout (``_forward_lane_kernel``); at D = 1024 from 1025 to 4096 rows, two
  rows per warp as the block kernel holds them (``_forward_wide_kernel``).
  More rows: a program per block of rows reads each row twice
  (``_forward_kernel``, the second read from cache).
- backward at D = 128 and 256 (``_backward_small_kernel``): one pass in the
  column-sum order of ``kernels/triton/column_sum_order.py``. Each program
  is one of ATen's CTAs and owns whole rows: per step it takes the rows of
  its four accumulators, adds each row's ``fl(g * xf)`` in ATen's row order,
  writes the input gradients and adds the weight's products, so x and dy are
  read once from DRAM. ``_combine`` (the column-sum module's last step, the
  same order, with a software-pipelined launch) then adds the CTAs.
- backward at other D: also one pass. ATen's sum over rows is ``4 stride``
  sequential fp32 sums, "chains": accumulator i of warp y of CTA z adds rows
  ``z BH + y + i stride + 4 stride j`` in order. A program runs the 4 chains
  of a CTA's warp one after another (or one chain, where more programs take
  less time: ``_chains_per_program``), with the next row's loads in flight
  and the row after that prefetched into L2. Per row it writes the input
  gradient and adds the weight's products into the chain's sums in
  registers; 4 chains are folded in shared memory as ``store_partials``
  folds a warp's accumulators, ``((a0 + a1) + a2) + a3``. The row's sum:

  - D from 1024 to 8160 (32 lanes per row; ``_backward_kernel``): the row is
    held as 16-byte vectors. Its products go to shared memory and come back
    as one (lane, e) chain per thread, added over the row's chunks by
    in-thread cumsums (Triton 3.9 runs them in order; the bitwise tests
    guard this), then lane_chain and the lanes' halving tree (a warp's
    butterfly).
  - other D (one warp below 1024, 16 warps for the 512 lanes above 8160;
    ``_backward_lane_kernel``): each thread holds its lane's columns, so its
    chains are in-thread, then lane_chain and the halving trees.

  The weight's sums end with ``_weight_grad_kernel`` (4 chains per program:
  each CTA's warp tree and the sum over the CTAs in one kernel), or with
  ``_fold_kernel`` and ``_combine`` (one chain per program).

No op contracts into an fma (``enable_fp_fusion=False``); rsqrt is
libdevice's, as ATen's, compiled without flushing denormals
(``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Both sums' orders belong to ATen's
reduction (and the weight's to the GPU's SM count); other torch builds or
GPUs can change them.
"""

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch._prims_common import is_non_overlapping_and_dense_or_false
from triton import knobs
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra.cuda import libdevice
from triton.runtime import driver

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
# From this D the backward's 32 lanes per row go through shared memory
# (_backward_kernel, 2 warps at this D, else 4); below, one warp holds a row
# (_backward_lane_kernel).
SHARED_FROM = 1024
# (columns per program, CTAs per warp per loop iteration) of
# _weight_grad_kernel.
WEIGHT_GRAD_LAUNCH = (8, 8)
# Columns per program and warps of the weight gradient's fold kernel.
FOLD_COLUMNS = 128
FOLD_WARPS = 4
# (columns per program, loads of 4 per stage, stages) of the dW combine.
FINAL_LAUNCH = (2, 8, 4)
FUSED_STAGES = 4
# The forward at D = 128 and 256: (up to rows, rows per program, warps,
# maxnreg) of _forward_block_kernel; above the last bound,
# _forward_small_kernel (16 rows and SMALL_FORWARD_WARPS warps per program).
# With 2 rows per thread, ptxas otherwise issues the second row's loads after
# the first row's sum (maxnreg 64 keeps them first).
BLOCK_FORWARD_LAUNCH = ((4096, 4, 2, None), (1 << 17, 8, 2, 64))
SMALL_FORWARD_WARPS = 4
# _forward_block_kernel at other D (D / 128 a power of 2): (above rows, up to
# rows, rows per program, warps, maxnreg) by D.
WIDE_FORWARD_LAUNCH = {1024: (1024, 4096, 2, 1, None)}
# Other D from SHARED_FROM, up to this many rows with 32 lanes: one row per
# program, its squares' chains through shared memory (_forward_row_kernel;
# 8 warps from D = 4096 up to 128 rows, else 4).
ROW_FORWARD_ROWS = 512
# Then, up to these rows by lanes (by D where it differs), one row per
# program held in ATen's lanes (_forward_lane_kernel), at D up to
# LANE_FORWARD_MAX_D with 32 lanes (each thread holds D / 32 columns). More
# rows: _forward_kernel.
LANE_FORWARD_ROWS = {32: 1024, 512: 256}
LANE_FORWARD_ROWS_BY_D = {1024: 8192, 2048: 2048, 2560: 2048}
LANE_FORWARD_MAX_D = 5120
# From this D the forward keeps x in L2 for its second read and streams the
# output past it.
_CACHE_HINTS_FROM = 2048
# No fma contraction, and libdevice's rsqrt without flushing denormals: with
# eps = 0, a row below about 1e-19 has a denormal mean, whose rsqrt native
# keeps finite.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


# (rows per program, warps, steps unrolled per loop iteration) of the forward,
# by lanes per row.
FORWARD_LAUNCH = {32: (4, 4, 4), 512: (1, 8, 4)}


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
# ... and where it differs at some row counts (an RL generator's prefill):
# (above rows, up to rows, (rows per program, warps, unroll)) by D.
FORWARD_LAUNCH_BY_ROWS = {
    2560: (2048, 8192, (1, 2, 4)),
    3072: (1024, 8192, (1, 2, 4)),
    5120: (2048, 4096, (1, 2, 4)),
}


def _row_launch(
    launch, lanes: int, d: int, by_d=None, rows=None
) -> tuple[int, int, int]:
    by_rows = FORWARD_LAUNCH_BY_ROWS.get(d) if rows is not None else None
    if by_rows is not None and by_rows[0] < rows <= by_rows[1]:
        by_d = {d: by_rows[2]}
    rows, warps, unroll = (by_d or {}).get(d) or launch[lanes]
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
def _row_offsets(rows, H: tl.constexpr, stride_t, stride_h):
    # x's row (t, h) = rows // H, rows % H, at x's strides; H = 0 when
    # stride_t = H * stride_h (rows evenly spaced, no division)
    r = rows.to(tl.int64)
    if H == 0:
        return r * stride_h
    else:
        return (r // H) * stride_t + (r % H) * stride_h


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


@gluon.jit
def _gl_row_offsets(r, H: gl.constexpr, stride_t, stride_h):
    # _row_offsets for one row
    if H == 0:
        return r * stride_h
    else:
        return (r // H) * stride_t + (r % H) * stride_h


@gluon.jit
def _gl_load(PTR, offs, mask, EVEN: gl.constexpr):
    # EVEN: every column is in the row (the rows are clamped to valid ones)
    if EVEN:
        return gl.load(PTR + offs)
    else:
        return gl.load(PTR + offs, mask=mask, other=0.0)


@gluon.jit
def _prefetch_l2(ptrs, pred):
    # Starts loading the line at each address where pred into L2 (no
    # registers, no wait).
    gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; }"
        "\n\tmov.u32 $0, 0;",
        "=r,l,r",
        [ptrs, pred],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _prefetch_row(
    X, DY, r, H: gl.constexpr, stride_t, stride_h, D: gl.constexpr, PL: gl.constexpr
):
    # Row r of x and dy into L2: thread k takes x's 128-byte line k, then
    # dy's line k - NL (NL lines per row), each line once.
    NL: gl.constexpr = (D + 63) // 64
    NT: gl.constexpr = 32 * gl.num_warps()
    x_row = X + _gl_row_offsets(r, H, stride_t, stride_h)
    dy_row = DY + r * D
    for k0 in gl.static_range(0, 2 * NL, NT):
        k = k0 + gl.arange(0, NT, layout=PL)
        is_x = k < NL
        off = gl.minimum(gl.where(is_x, k, k - NL) * 64, D - 1)
        _prefetch_l2(x_row + off, is_x.to(gl.int32))
        _prefetch_l2(dy_row + off, ((~is_x) & (k < 2 * NL)).to(gl.int32))


@gluon.jit
def _program_rows(row0, n, stride, CPP: gl.constexpr):
    # The rows of program pid: chains (zy, i) for i in [i0, i0 + CPP) of
    # ATen's column sum (zy = z BH + y: CTA z, warp y), chain i over rows
    # zy + i stride + 4 stride j of the piece, in order.
    pid = gl.program_id(0)
    if CPP == 4:
        zy = pid
        i0 = 0
    else:
        zy = pid // 4
        i0 = pid % 4
    total = 0
    for k in gl.static_range(CPP):
        total += gl.maximum(gl.cdiv(n - (zy + (i0 + k) * stride), 4 * stride), 0)
    return row0 + zy + i0 * stride, total


@gluon.jit
def _next_row(r, k, first, stride, end):
    # The row after r (chain k, of first rows first + i stride) in the
    # program's order, whether r is its chain's last, and the row after that.
    last = r + 4 * stride >= end
    rn = gl.where(last, first + (k + 1) * stride, r + 4 * stride)
    k2 = k + last.to(gl.int32) + 1
    r2 = gl.where(rn + 4 * stride >= end, first + k2 * stride, rn + 4 * stride)
    return rn, last, gl.minimum(r2, end - 1)


@gluon.jit
def _columns(NP: gl.constexpr, C0: gl.constexpr, L: gl.constexpr):
    # [NP, 128]: columns 128 (C0 + c) + t, the chunks C0 + c of a row
    c = gl.arange(0, NP, layout=gl.SliceLayout(1, L))
    t = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    return (gl.expand_dims(c, 1) + C0) * 128 + gl.expand_dims(t, 0)


@gluon.jit
def _chain_ends(v, carry, cidx, NP: gl.constexpr, FIRST: gl.constexpr):
    # [NP, ...] with the chunk axis in-thread -> each chain's sum over the
    # NP chunks in order, from +0 (FIRST) or carry: in-thread cumsums
    # (Triton 3.9 runs them in order; the bitwise tests guard this).
    if FIRST:
        v = gl.where(cidx == 0, v + 0.0, v)
    else:
        v = gl.where(cidx == 0, gl.expand_dims(carry, 0) + v, v)
    return gl.sum(gl.where(cidx == NP - 1, gl.cumsum(v, axis=0), -0.0), axis=0)


@gluon.jit
def _smem_chain_ends(
    v_smem, carry, NP: gl.constexpr, CL: gl.constexpr, FIRST: gl.constexpr
):
    v = v_smem.load(CL)
    cidx = gl.expand_dims(gl.arange(0, NP, layout=gl.SliceLayout(1, CL)), 1)
    return _chain_ends(v, carry, cidx, NP, FIRST)


@gluon.jit
def _lane_sums(ends, LANES: gl.constexpr):
    # [LANES * 4] chain sums (column 4 lane + e) -> the row's sum:
    # lane_chain over e, then the halving trees (gl.sum's butterflies)
    q0, q1 = gl.split(gl.reshape(ends, [LANES, 2, 2]))
    e0, e2 = gl.split(q0)
    e1, e3 = gl.split(q1)
    return gl.sum(((e0 + e1) + e2) + e3, axis=0)


@gluon.jit
def _store_out(Y, r, D: gl.constexpr, col, m, w, xf, rstd, EVEN: gl.constexpr):
    # the output's columns col of row r, fl(fl(1 + w) fl(xf rstd)) rounded
    y = ((1.0 + w.to(gl.float32)) * (xf * rstd)).to(Y.dtype.element_ty)
    if EVEN:
        gl.store(Y + r * D + col, y)
    else:
        gl.store(Y + r * D + col, y, mask=m)


@gluon.jit
def _forward_row_kernel(
    X,
    W,
    Y,
    RSTD,
    H: gl.constexpr,
    stride_t,
    stride_h,
    factor,
    eps,
    D: gl.constexpr,
    NA: gl.constexpr,
    NB: gl.constexpr,
    DLA: gl.constexpr,
    DLB: gl.constexpr,
    CLA: gl.constexpr,
    CLB: gl.constexpr,
    QL: gl.constexpr,
    EVEN: gl.constexpr,
):
    # One row per program, 32 lanes in ATen's row sum, few rows: x and the
    # weight are loaded at once as _backward_kernel's pieces of 16-byte
    # vectors (DLA, DLB), the squares go to shared memory and come back as
    # one (lane, e) chain per thread (CLA, CLB), and the output is written
    # from the registers.
    r = gl.program_id(0).to(gl.int64)
    x_row = _gl_row_offsets(r, H, stride_t, stride_h)
    col_a = _columns(NA, 0, DLA)
    m_a = col_a < D
    w_a = _gl_load(W, col_a, m_a, EVEN)
    x_a = _gl_load(X, x_row + col_a, m_a, EVEN)
    if NB > 0:
        col_b = _columns(NB, NA, DLB)
        m_b = col_b < D
        w_b = _gl_load(W, col_b, m_b, EVEN)
        x_b = _gl_load(X, x_row + col_b, m_b, EVEN)
    smem_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    xf_a = x_a.to(gl.float32)
    va_smem = gl.allocate_shared_memory(gl.float32, [NA, 128], smem_l, xf_a * xf_a)
    if NB > 0:
        xf_b = x_b.to(gl.float32)
        vb_smem = gl.allocate_shared_memory(gl.float32, [NB, 128], smem_l, xf_b * xf_b)
    lanes_smem = gl.allocate_shared_memory(gl.float32, [32, 4], smem_l)
    gl.barrier()
    ends = _smem_chain_ends(va_smem, 0.0, NA, CLA, True)
    if NB > 0:
        carry = gl.convert_layout(ends, gl.SliceLayout(0, CLB))
        ends = _smem_chain_ends(vb_smem, carry, NB, CLB, False)
    lanes_smem.reshape([128]).store(ends)
    gl.barrier()
    rstd = libdevice.rsqrt(_lane_sums(lanes_smem.load(QL), 32) * factor + eps)
    gl.store(RSTD + r, rstd)
    _store_out(Y, r, D, col_a, m_a, w_a, xf_a, rstd, EVEN)
    if NB > 0:
        _store_out(Y, r, D, col_b, m_b, w_b, xf_b, rstd, EVEN)


@gluon.jit
def _lane_pair_sums(acc, BM: gl.constexpr):
    # [BM, 128] lane accumulators (column 4 lane + e), 8 adjacent columns
    # (lanes 2 t and 2 t + 1) per thread -> [BM] row sums: lane_chain
    # in-thread, then the lanes' halving tree, whose steps but the last pair
    # even lanes with even and odd with odd: two butterflies over the 16
    # threads, then the even sum plus the odd one.
    q0, q1 = gl.split(gl.reshape(acc, [BM, 16, 2, 2, 2]))
    e0, e2 = gl.split(q0)
    e1, e3 = gl.split(q1)
    even, odd = gl.split(((e0 + e1) + e2) + e3)
    return gl.sum(even, axis=1) + gl.sum(odd, axis=1)


@gluon.jit
def _forward_block_kernel(
    X,
    W,
    Y,
    RSTD,
    R,
    H: gl.constexpr,
    stride_t,
    stride_h,
    factor,
    eps,
    D: gl.constexpr,
    BM: gl.constexpr,
    XL: gl.constexpr,
    EVEN: gl.constexpr,
    SAVE: gl.constexpr,
):
    # D = 128 or 256 (one or two chunks of 4 L = 128 columns, 32 lanes): BM
    # rows per program as 16-byte vectors. A thread holds 8 adjacent columns
    # (lanes 2 t and 2 t + 1) of each chunk of its rows (XL), so each lane's
    # sum over the chunks, onto +0, and over its 4 columns is in-thread, then
    # _lane_pair_sums. x and the weight are loaded at once (x evict_first:
    # read once; the weight evict_last: every program reads it), and the
    # output is written from the registers. EVEN: R is a multiple of BM, no
    # masks (masked, the loads and stores of a block of 32k rows of 512-byte
    # rows with 1 KB between them take 6% longer on GB300).
    NC: gl.constexpr = D // 128
    rows = gl.program_id(0) * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, XL))
    rmask = rows < R
    t = gl.expand_dims(gl.arange(0, 128, layout=gl.SliceLayout(0, XL)), 0)
    r = rows.to(gl.int64)
    x_ptr = X + gl.expand_dims(_gl_row_offsets(r, H, stride_t, stride_h), 1) + t
    y_ptr = Y + gl.expand_dims(r * D, 1) + t
    m = gl.expand_dims(rmask, 1) & (t < 128)
    w0 = gl.load(W + t, eviction_policy="evict_last")
    x0 = _gl_load_rows(x_ptr, m, EVEN).to(gl.float32)
    acc = 0.0 + x0 * x0
    if NC == 2:
        w1 = gl.load(W + 128 + t, eviction_policy="evict_last")
        x1 = _gl_load_rows(x_ptr + 128, m, EVEN).to(gl.float32)
        acc = acc + x1 * x1
    rstd = gl.convert_layout(
        libdevice.rsqrt(_lane_pair_sums(acc, BM) * factor + eps),
        gl.SliceLayout(1, XL),
    )
    if SAVE:
        if EVEN:
            gl.store(RSTD + rows, rstd)
        else:
            gl.store(RSTD + rows, rstd, mask=rmask)
    rs = gl.expand_dims(rstd, 1)
    _gl_store_rows(y_ptr, (1.0 + w0.to(gl.float32)) * (x0 * rs), m, EVEN)
    if NC == 2:
        _gl_store_rows(y_ptr + 128, (1.0 + w1.to(gl.float32)) * (x1 * rs), m, EVEN)


@gluon.jit
def _gl_load_rows(ptr, m, EVEN: gl.constexpr):
    # x's rows, read once (L2's evict_first)
    if EVEN:
        return gl.load(ptr, eviction_policy="evict_first")
    else:
        return gl.load(ptr, mask=m, other=0.0, eviction_policy="evict_first")


@gluon.jit
def _gl_store_rows(ptr, y, m, EVEN: gl.constexpr):
    y = y.to(ptr.dtype.element_ty)
    if EVEN:
        gl.store(ptr, y)
    else:
        gl.store(ptr, y, mask=m)


@gluon.jit
def _forward_wide_kernel(
    X,
    W,
    Y,
    RSTD,
    R,
    H: gl.constexpr,
    stride_t,
    stride_h,
    factor,
    eps,
    D: gl.constexpr,
    BM: gl.constexpr,
    XL: gl.constexpr,
    AL: gl.constexpr,
    EVEN: gl.constexpr,
    SAVE: gl.constexpr,
):
    # _forward_block_kernel's layout at D = 128 NC, NC a power of 2 from 4,
    # all of a row's chunks held at once (XL: [BM, NC, 128], a thread's
    # chunks in-thread): each lane's chains over the chunks are in-thread
    # cumsums (Triton 3.9 runs them in order; the bitwise tests guard this).
    # The rows are clamped to valid ones for the loads.
    NC: gl.constexpr = D // 128
    RL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, XL))
    WL: gl.constexpr = gl.SliceLayout(0, XL)
    rows = gl.program_id(0) * BM + gl.arange(0, BM, layout=RL)
    rmask = rows < R
    if not EVEN:
        rows = gl.minimum(rows, R - 1)
    cw = gl.expand_dims(gl.arange(0, NC, layout=gl.SliceLayout(1, WL)), 1) * 128
    cw = cw + gl.expand_dims(gl.arange(0, 128, layout=gl.SliceLayout(0, WL)), 0)
    col = gl.expand_dims(cw, 0)
    r = rows.to(gl.int64)
    x_row = gl.expand_dims(
        gl.expand_dims(_gl_row_offsets(r, H, stride_t, stride_h), 1), 2
    )
    w = gl.load(W + cw, eviction_policy="evict_last")
    xf = gl.load(X + x_row + col, eviction_policy="evict_first").to(gl.float32)
    c = gl.arange(0, NC, layout=gl.SliceLayout(0, gl.SliceLayout(2, XL)))
    cidx = gl.expand_dims(gl.expand_dims(c, 0), 2)
    v = xf * xf
    v = gl.where(cidx == 0, v + 0.0, v)
    ends = gl.sum(gl.where(cidx == NC - 1, gl.cumsum(v, axis=1), -0.0), axis=1)
    s = _lane_pair_sums(gl.convert_layout(ends, AL), BM)
    rstd = gl.convert_layout(libdevice.rsqrt(s * factor + eps), RL)
    if SAVE:
        if EVEN:
            gl.store(RSTD + rows, rstd)
        else:
            gl.store(RSTD + rows, rstd, mask=rmask)
    rs = gl.expand_dims(gl.expand_dims(rstd, 1), 2)
    y = (gl.expand_dims(1.0 + w.to(gl.float32), 0) * (xf * rs)).to(Y.dtype.element_ty)
    y_row = gl.expand_dims(gl.expand_dims(r * D, 1), 2)
    if EVEN:
        gl.store(Y + y_row + col, y)
    else:
        m = gl.expand_dims(gl.expand_dims(rmask, 1), 2) & (col < D)
        gl.store(Y + y_row + col, y, mask=m)


@gluon.jit
def _backward_kernel(
    DY,
    X,
    W,
    RSTD,
    DX,
    ACC,
    row0,
    n,
    H: gl.constexpr,
    stride_t,
    stride_h,
    stride,
    inv_d,
    D: gl.constexpr,
    NA: gl.constexpr,
    NB: gl.constexpr,
    DLA: gl.constexpr,
    DLB: gl.constexpr,
    CLA: gl.constexpr,
    CLB: gl.constexpr,
    QL: gl.constexpr,
    PL: gl.constexpr,
    CPP: gl.constexpr,
    EVEN: gl.constexpr,
):
    # 32 lanes per row in ATen's row sum (D <= 8160). The program runs its
    # chains' rows in order (_program_rows), with the next row's loads in
    # flight and the one after in L2. A row is held as chunks of 128
    # columns, pieces A (NA chunks) and B (NB), each thread 16-byte vectors
    # (DLA, DLB). Its products fl(fl(dy (1 + w)) xf) go to shared memory and
    # come back as one (lane, e) chain per thread (CLA, CLB: column t of
    # each chunk, t = 4 lane + e), summed over the chunks in order; the 128
    # chain sums go through shared memory again for lane_chain over e and
    # the halving tree over the lanes (gl.sum's butterfly). Two barriers per
    # row; each buffer is rewritten only after the next barrier. The
    # weight's products go into the chain's accumulator; with CPP = 4 the
    # program's 4 chains are folded in shared memory (each thread its own
    # elements) as store_partials folds them, ((a0 + a1) + a2) + a3.
    first, total = _program_rows(row0, n, stride, CPP)
    end = row0 + n
    col_a = _columns(NA, 0, DLA)
    m_a = col_a < D
    if NB > 0:
        col_b = _columns(NB, NA, DLB)
        m_b = col_b < D
    smem_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    va_smem = gl.allocate_shared_memory(gl.float32, [NA, 128], smem_l)
    if NB > 0:
        vb_smem = gl.allocate_shared_memory(gl.float32, [NB, 128], smem_l)
    lanes_smem = gl.allocate_shared_memory(gl.float32, [32, 4], smem_l)
    w1_a = 1.0 + gl.load(W + col_a, mask=m_a, other=0.0).to(gl.float32)
    acc_a = gl.zeros([NA, 128], gl.float32, DLA)
    if NB > 0:
        w1_b = 1.0 + gl.load(W + col_b, mask=m_b, other=0.0).to(gl.float32)
        acc_b = gl.zeros([NB, 128], gl.float32, DLB)
    if CPP > 1:
        fa_smem = gl.allocate_shared_memory(gl.float32, [NA, 128], smem_l, acc_a)
        if NB > 0:
            fb_smem = gl.allocate_shared_memory(gl.float32, [NB, 128], smem_l, acc_b)
    k = 0
    r = first.to(gl.int64)
    rc = gl.minimum(r, end - 1)
    x_row = _gl_row_offsets(rc, H, stride_t, stride_h)
    x_a = _gl_load(X, x_row + col_a, m_a, EVEN)
    dy_a = _gl_load(DY, rc * D + col_a, m_a, EVEN)
    if NB > 0:
        x_b = _gl_load(X, x_row + col_b, m_b, EVEN)
        dy_b = _gl_load(DY, rc * D + col_b, m_b, EVEN)
    rstd = gl.load(RSTD + rc)
    for _ in range(0, total):
        rn, last, r2 = _next_row(r, k, first, stride, end)
        _prefetch_row(X, DY, r2, H, stride_t, stride_h, D, PL)
        rnc = gl.minimum(rn, end - 1)
        nx_row = _gl_row_offsets(rnc, H, stride_t, stride_h)
        nx_a = _gl_load(X, nx_row + col_a, m_a, EVEN)
        ndy_a = _gl_load(DY, rnc * D + col_a, m_a, EVEN)
        if NB > 0:
            nx_b = _gl_load(X, nx_row + col_b, m_b, EVEN)
            ndy_b = _gl_load(DY, rnc * D + col_b, m_b, EVEN)
        nrstd = gl.load(RSTD + rnc)
        xf_a = x_a.to(gl.float32)
        dyf_a = dy_a.to(gl.float32)
        g_a = dyf_a * w1_a
        va_smem.store(g_a * xf_a)
        acc_a += dyf_a * (xf_a * rstd)
        if NB > 0:
            xf_b = x_b.to(gl.float32)
            dyf_b = dy_b.to(gl.float32)
            g_b = dyf_b * w1_b
            vb_smem.store(g_b * xf_b)
            acc_b += dyf_b * (xf_b * rstd)
        gl.barrier()
        ends = _smem_chain_ends(va_smem, 0.0, NA, CLA, True)
        if NB > 0:
            carry = gl.convert_layout(ends, gl.SliceLayout(0, CLB))
            ends = _smem_chain_ends(vb_smem, carry, NB, CLB, False)
        lanes_smem.reshape([128]).store(ends)
        gl.barrier()
        q0, q1 = gl.split(gl.reshape(lanes_smem.load(QL), [32, 2, 2]))
        e0, e2 = gl.split(q0)
        e1, e3 = gl.split(q1)
        gr = gl.sum(((e0 + e1) + e2) + e3, axis=0)
        c = ((-0.5 * gr) * ((rstd * rstd) * rstd)) * inv_d
        dx_a = (g_a * rstd + c * (2.0 * xf_a)).to(DX.dtype.element_ty)
        if EVEN:
            gl.store(DX + r * D + col_a, dx_a)
        else:
            gl.store(DX + r * D + col_a, dx_a, mask=m_a)
        if NB > 0:
            dx_b = (g_b * rstd + c * (2.0 * xf_b)).to(DX.dtype.element_ty)
            if EVEN:
                gl.store(DX + r * D + col_b, dx_b)
            else:
                gl.store(DX + r * D + col_b, dx_b, mask=m_b)
        if CPP > 1:
            if last:
                # a chain that starts at +0 never holds -0, so the fold
                # starting at +0 equals store_partials' ((a0 + a1) + a2) + a3
                fa_smem.store(fa_smem.load(DLA) + acc_a)
                acc_a = gl.zeros([NA, 128], gl.float32, DLA)
                if NB > 0:
                    fb_smem.store(fb_smem.load(DLB) + acc_b)
                    acc_b = gl.zeros([NB, 128], gl.float32, DLB)
                k += 1
        x_a = nx_a
        dy_a = ndy_a
        if NB > 0:
            x_b = nx_b
            dy_b = ndy_b
        rstd = nrstd
        r = rn
    if CPP > 1:
        acc_a = fa_smem.load(DLA)
        if NB > 0:
            acc_b = fb_smem.load(DLB)
    out = ACC + gl.program_id(0).to(gl.int64) * D
    gl.store(out + col_a, acc_a, mask=m_a)
    if NB > 0:
        gl.store(out + col_b, acc_b, mask=m_b)


@gluon.jit
def _lane_columns(
    NP: gl.constexpr, C0: gl.constexpr, LANES: gl.constexpr, L: gl.constexpr
):
    # [NP, LANES, 4]: columns 4 LANES (C0 + c) + 4 l + e, and the chunk c
    c = gl.arange(0, NP, layout=gl.SliceLayout(1, gl.SliceLayout(2, L)))
    lane = gl.arange(0, LANES, layout=gl.SliceLayout(0, gl.SliceLayout(2, L)))
    e = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, L)))
    cidx = gl.expand_dims(gl.expand_dims(c, 1), 2)
    lane = gl.expand_dims(gl.expand_dims(lane, 0), 2)
    col = (cidx + C0) * (4 * LANES) + lane * 4
    return col + gl.expand_dims(gl.expand_dims(e, 0), 1), cidx


@gluon.jit
def _forward_lane_kernel(
    X,
    W,
    Y,
    RSTD,
    H: gl.constexpr,
    stride_t,
    stride_h,
    factor,
    eps,
    D: gl.constexpr,
    LANES: gl.constexpr,
    NA: gl.constexpr,
    NB: gl.constexpr,
    DLA: gl.constexpr,
    DLB: gl.constexpr,
    EVEN: gl.constexpr,
):
    # One row per program in ATen's lane layout, as _backward_lane_kernel
    # holds it: each thread's chains over the chunks are in-thread. x and
    # the weight are loaded at once and the output is written from the
    # registers.
    r = gl.program_id(0).to(gl.int64)
    x_row = _gl_row_offsets(r, H, stride_t, stride_h)
    col_a, c_a = _lane_columns(NA, 0, LANES, DLA)
    m_a = col_a < D
    w_a = _gl_load(W, col_a, m_a, EVEN)
    x_a = _gl_load(X, x_row + col_a, m_a, EVEN)
    if NB > 0:
        col_b, c_b = _lane_columns(NB, NA, LANES, DLB)
        m_b = col_b < D
        w_b = _gl_load(W, col_b, m_b, EVEN)
        x_b = _gl_load(X, x_row + col_b, m_b, EVEN)
    xf_a = x_a.to(gl.float32)
    ends = _chain_ends(xf_a * xf_a, 0.0, c_a, NA, True)
    if NB > 0:
        xf_b = x_b.to(gl.float32)
        carry = gl.convert_layout(ends, gl.SliceLayout(0, DLB))
        ends = _chain_ends(xf_b * xf_b, carry, c_b, NB, False)
    rstd = libdevice.rsqrt(_lane_sums(ends, LANES) * factor + eps)
    gl.store(RSTD + r, rstd)
    _store_out(Y, r, D, col_a, m_a, w_a, xf_a, rstd, EVEN)
    if NB > 0:
        _store_out(Y, r, D, col_b, m_b, w_b, xf_b, rstd, EVEN)


@gluon.jit
def _backward_lane_kernel(
    DY,
    X,
    W,
    RSTD,
    DX,
    ACC,
    row0,
    n,
    H: gl.constexpr,
    stride_t,
    stride_h,
    stride,
    inv_d,
    D: gl.constexpr,
    LANES: gl.constexpr,
    NA: gl.constexpr,
    NB: gl.constexpr,
    DLA: gl.constexpr,
    DLB: gl.constexpr,
    PL: gl.constexpr,
    CPP: gl.constexpr,
    EVEN: gl.constexpr,
):
    # A row in ATen's lane layout: thread (warp y, lane x) is lane x + 32 y
    # of the LANES (32: one warp; 512: 16 warps) and holds its columns
    # 4 LANES c + 4 lane + e, so its chains over the chunks are in-thread;
    # then lane_chain over e and the halving trees over each warp's lanes
    # and over the warps (gl.sum's butterflies). Rows, prefetch and fold as
    # _backward_kernel.
    first, total = _program_rows(row0, n, stride, CPP)
    end = row0 + n
    col_a, c_a = _lane_columns(NA, 0, LANES, DLA)
    m_a = col_a < D
    if NB > 0:
        col_b, c_b = _lane_columns(NB, NA, LANES, DLB)
        m_b = col_b < D
    w1_a = 1.0 + gl.load(W + col_a, mask=m_a, other=0.0).to(gl.float32)
    acc_a = gl.zeros([NA, LANES, 4], gl.float32, DLA)
    if NB > 0:
        w1_b = 1.0 + gl.load(W + col_b, mask=m_b, other=0.0).to(gl.float32)
        acc_b = gl.zeros([NB, LANES, 4], gl.float32, DLB)
    smem_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    if CPP > 1:
        fa_smem = gl.allocate_shared_memory(gl.float32, [NA, LANES, 4], smem_l, acc_a)
        if NB > 0:
            fb_smem = gl.allocate_shared_memory(
                gl.float32, [NB, LANES, 4], smem_l, acc_b
            )
    k = 0
    r = first.to(gl.int64)
    rc = gl.minimum(r, end - 1)
    x_row = _gl_row_offsets(rc, H, stride_t, stride_h)
    x_a = _gl_load(X, x_row + col_a, m_a, EVEN)
    dy_a = _gl_load(DY, rc * D + col_a, m_a, EVEN)
    if NB > 0:
        x_b = _gl_load(X, x_row + col_b, m_b, EVEN)
        dy_b = _gl_load(DY, rc * D + col_b, m_b, EVEN)
    rstd = gl.load(RSTD + rc)
    for _ in range(0, total):
        rn, last, r2 = _next_row(r, k, first, stride, end)
        _prefetch_row(X, DY, r2, H, stride_t, stride_h, D, PL)
        rnc = gl.minimum(rn, end - 1)
        nx_row = _gl_row_offsets(rnc, H, stride_t, stride_h)
        nx_a = _gl_load(X, nx_row + col_a, m_a, EVEN)
        ndy_a = _gl_load(DY, rnc * D + col_a, m_a, EVEN)
        if NB > 0:
            nx_b = _gl_load(X, nx_row + col_b, m_b, EVEN)
            ndy_b = _gl_load(DY, rnc * D + col_b, m_b, EVEN)
        nrstd = gl.load(RSTD + rnc)
        xf_a = x_a.to(gl.float32)
        dyf_a = dy_a.to(gl.float32)
        g_a = dyf_a * w1_a
        acc_a += dyf_a * (xf_a * rstd)
        ends = _chain_ends(g_a * xf_a, 0.0, c_a, NA, True)
        if NB > 0:
            xf_b = x_b.to(gl.float32)
            dyf_b = dy_b.to(gl.float32)
            g_b = dyf_b * w1_b
            acc_b += dyf_b * (xf_b * rstd)
            carry = gl.convert_layout(ends, gl.SliceLayout(0, DLB))
            ends = _chain_ends(g_b * xf_b, carry, c_b, NB, False)
        q0, q1 = gl.split(gl.reshape(ends, [LANES, 2, 2]))
        e0, e2 = gl.split(q0)
        e1, e3 = gl.split(q1)
        gr = gl.sum(((e0 + e1) + e2) + e3, axis=0)
        c = ((-0.5 * gr) * ((rstd * rstd) * rstd)) * inv_d
        dx_a = (g_a * rstd + c * (2.0 * xf_a)).to(DX.dtype.element_ty)
        if EVEN:
            gl.store(DX + r * D + col_a, dx_a)
        else:
            gl.store(DX + r * D + col_a, dx_a, mask=m_a)
        if NB > 0:
            dx_b = (g_b * rstd + c * (2.0 * xf_b)).to(DX.dtype.element_ty)
            if EVEN:
                gl.store(DX + r * D + col_b, dx_b)
            else:
                gl.store(DX + r * D + col_b, dx_b, mask=m_b)
        if CPP > 1:
            if last:
                fa_smem.store(fa_smem.load(DLA) + acc_a)
                acc_a = gl.zeros([NA, LANES, 4], gl.float32, DLA)
                if NB > 0:
                    fb_smem.store(fb_smem.load(DLB) + acc_b)
                    acc_b = gl.zeros([NB, LANES, 4], gl.float32, DLB)
                k += 1
        x_a = nx_a
        dy_a = ndy_a
        if NB > 0:
            x_b = nx_b
            dy_b = ndy_b
        rstd = nrstd
        r = rn
    if CPP > 1:
        acc_a = fa_smem.load(DLA)
        if NB > 0:
            acc_b = fb_smem.load(DLB)
    out = ACC + gl.program_id(0).to(gl.int64) * D
    gl.store(out + col_a, acc_a, mask=m_a)
    if NB > 0:
        gl.store(out + col_b, acc_b, mask=m_b)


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


@triton.jit
def _tree4(f0, f1, f2, f3):
    # warp_tree over 4: w[y] += w[y + 2], then w[0] += w[1]
    return (f0 + f2) + (f1 + f3)


@triton.jit
def _rows4(s, CB: tl.constexpr):
    # [4, CB] -> its 4 rows
    a = tl.reshape(tl.permute(tl.reshape(s, [2, 2, CB]), (2, 0, 1)), [CB, 2, 2])
    lo, hi = tl.split(a)  # rows 0, 2 and rows 1, 3
    s0, s2 = tl.split(lo)
    s1, s3 = tl.split(hi)
    return s0, s1, s2, s3


@triton.jit
def _weight_grad_kernel(
    FOLD,
    OUT,
    ctas,
    C,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # The weight's column sum from the backward kernels' folds (CPP = 4):
    # FOLD row z BH + y is ((a0 + a1) + a2) + a3 of warp y of CTA z. CTA z's
    # result is warp_tree over y (store_partials); warp y' adds CTAs y',
    # y' + BH, .. in order from +0, then warp_tree over y'
    # (combine_partials; with one CTA, its result: +0 + s = s, as no sum
    # here holds -0). Plus OUT with ACCUMULATE (a later row piece).
    tl.static_assert(BH == 1 or BH == 4, "column_sum_config's heights at C >= 128")
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    s = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(tl.cdiv(ctas, BH), UNROLL)):
        for u in tl.static_range(UNROLL):
            z = tl.arange(0, BH) + BH * (j * UNROLL + u)
            m = (z < ctas)[:, None] & cmask[None, :]
            rows = FOLD + (z * BH).to(tl.int64)[:, None] * C + cols[None, :]
            if BH == 4:
                f0 = tl.load(rows, mask=m, other=0.0)
                f1 = tl.load(rows + C, mask=m, other=0.0)
                f2 = tl.load(rows + 2 * C, mask=m, other=0.0)
                f3 = tl.load(rows + 3 * C, mask=m, other=0.0)
                s = s + _tree4(f0, f1, f2, f3)
            else:
                s = s + tl.load(rows, mask=m, other=0.0)
    if BH == 4:
        s0, s1, s2, s3 = _rows4(s, CB)
        out = _tree4(s0, s1, s2, s3)
    else:
        out = tl.reshape(s, [CB])
    if ACCUMULATE:
        out = tl.load(OUT + cols, mask=cmask, other=0.0) + out
    tl.store(OUT + cols, out, mask=cmask)


def _combine(part, out, ctas, *, accumulate: bool):
    """``column_sum_order.combine`` (the same order) with a launch tuned for
    long chains: ``part`` (a one-sum ``partials``) into ``out[0]``."""
    _, c, height, _ = part.shape
    cb, unroll, stages = FINAL_LAUNCH
    _final_kernel[(triton.cdiv(c, cb),)](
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
    return _shape_layout(x.shape, x.stride())


def _shape_layout(shape, strides):
    """``_layout`` of an ``x`` of this shape and these strides."""
    if len(shape) == 2:
        return shape[0], 0, strides[0], strides[0]
    if strides[0] == shape[1] * strides[1] or shape[0] == 1:
        return shape[0] * shape[1], 0, strides[0], strides[1]
    return shape[0] * shape[1], shape[1], strides[0], strides[1]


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


def forward(x_TD, weight_D, *, eps: float, save_rstd: bool = True):
    """``(out_TD, rstd_R)``: the output (contiguous, ``x_TD``'s dtype) and each
    row's fp32 rstd, for the backward; None for rstd unless ``save_rstd``
    (the block kernels then don't write one, the others write a scratch one,
    as their codegen without the store runs slower)."""
    plan = _forward_plan(x_TD.shape, x_TD.stride(), save_rstd)
    # (empty_like takes the least host time of the allocations)
    out = torch.empty_like(x_TD, memory_format=torch.contiguous_format)
    # A block kernel that doesn't save rstd takes the output as its (unused)
    # rstd pointer.
    rstd = out
    if plan.rstd_rows:
        rstd = torch.empty(plan.rstd_rows, dtype=torch.float32, device=x_TD.device)
    _launch(plan, x_TD, weight_D, out, rstd, float(eps))
    return out, rstd if save_rstd else None


class _Plan(NamedTuple):
    """One shape's forward launch (``_forward_plan``): ``kernel`` on
    ``programs`` programs, its arguments ``(X, W, Y, RSTD, *head, eps,
    *tail)``, its launch options, the rows of rstd it writes (0: none), and
    the kernel as compiled for it, by device and the weight's dtype
    (``_launch``)."""

    kernel: object
    programs: int
    head: tuple
    tail: tuple
    options: dict
    rstd_rows: int
    compiled: dict


@functools.cache
def _forward_plan(shape: tuple, strides: tuple, save_rstd: bool) -> _Plan:
    """forward's launch for an ``x_TD`` of this shape and these strides,
    computed once per shape and kept: the kernel, its launch shape and
    layouts, and the mean factor."""
    d = shape[-1]
    num_rows, num_heads, stride_t, stride_h = _shape_layout(shape, strides)
    lanes = row_sum_order.config(num_rows, d, element_size=4).lanes
    factor = row_sum_order.mean_factor(num_rows, d)
    # The scalars before eps: with the row count (R) or without.
    with_rows = (num_rows, num_heads, stride_t, stride_h, factor)
    per_row = (num_heads, stride_t, stride_h, factor)

    def plan(kernel, programs, head, tail, warps, maxnreg=None, rstd_rows=num_rows):
        options = dict(num_warps=warps, **_OPTIONS)
        if maxnreg is not None:
            options["maxnreg"] = maxnreg
        return _Plan(kernel, programs, head, tail, options, rstd_rows, {})

    block = _block_launch(d, lanes, num_rows)
    if block is not None:
        rows, warps, maxnreg = block
        lanes2d = gl.BlockedLayout([1, 8], [2, 16], [warps, 1], [1, 0])
        even = num_rows % rows == 0
        if d in (128, 256):
            kernel = _forward_block_kernel
            tail = (d, rows, lanes2d, even, save_rstd)
        else:
            nc = d // 128
            xl = gl.BlockedLayout([1, nc, 8], [2, 1, 16], [warps, 1, 1], [2, 1, 0])
            kernel = _forward_wide_kernel
            tail = (d, rows, xl, lanes2d, even, save_rstd)
        return plan(
            kernel,
            triton.cdiv(num_rows, rows),
            with_rows,
            tail,
            warps,
            maxnreg,
            rstd_rows=num_rows if save_rstd else 0,
        )
    if d in (128, 256) and lanes == 32:
        return plan(
            _forward_small_kernel,
            triton.cdiv(num_rows, 16),
            with_rows,
            (d, lanes, 16, d // 128),
            SMALL_FORWARD_WARPS,
        )
    chunk = 4 * lanes
    na, nb = _pieces(triton.cdiv(d, chunk))
    even = d == (na + nb) * chunk
    if d >= SHARED_FROM and lanes == 32 and num_rows <= ROW_FORWARD_ROWS:
        warps = 8 if d >= 4096 and num_rows <= 128 else 4
        layouts = (
            _row_layout(na, warps),
            _row_layout(max(nb, 1), warps),
            _chain_layout(na, warps),
            _chain_layout(max(nb, 1), warps),
            gl.BlockedLayout([1, 4], [32, 1], [warps, 1], [1, 0]),
        )
        return plan(
            _forward_row_kernel,
            num_rows,
            per_row,
            (d, na, nb, *layouts, even),
            warps,
        )
    lane_rows = LANE_FORWARD_ROWS[lanes]
    if lanes == 32:
        lane_rows = LANE_FORWARD_ROWS_BY_D.get(d, lane_rows)
    if (
        d >= SHARED_FROM
        and num_rows <= lane_rows
        and (lanes > 32 or d <= LANE_FORWARD_MAX_D)
    ):
        warps = lanes // 32
        layouts = (_lane_layout(na, warps), _lane_layout(max(nb, 1), warps))
        return plan(
            _forward_lane_kernel,
            num_rows,
            per_row,
            (d, lanes, na, nb, *layouts, even),
            warps,
        )
    rows, warps, unroll = _row_launch(
        FORWARD_LAUNCH, lanes, d, FORWARD_LAUNCH_BY_D, num_rows
    )
    return plan(
        _forward_kernel,
        triton.cdiv(num_rows, rows),
        with_rows,
        (d, lanes, rows, unroll, _out_block(d, rows, warps), d >= _CACHE_HINTS_FROM),
        warps,
    )


def _launch(plan: _Plan, x_TD, weight_D, out, rstd, eps: float) -> None:
    """Launch ``plan``'s kernel on the current stream.

    A ``JITFunction`` launch specializes its arguments and builds its cache
    key (the Gluon layouts among them) on every call: about 30 us of host
    time here, ten times the forward's kernel time at RL decode sizes. The
    launch after the first for a shape is the compiled kernel's, as
    ``JITFunction.run`` does after its lookup, with the tensors' addresses
    as integers (which Triton's launcher takes as they are). The shape fixes
    everything else Triton specializes on (the integers' values; the
    tensors are bf16 but the weight; the output and rstd are fresh), so a
    16-byte aligned ``x_TD`` and weight take it.
    """
    device = torch.cuda.current_device()
    addresses = (x_TD.data_ptr(), weight_D.data_ptr(), out.data_ptr(), rstd.data_ptr())
    aligned = (addresses[0] | addresses[1] | addresses[2] | addresses[3]) % 16 == 0
    key = (device, weight_D.dtype)
    compiled = plan.compiled.get(key) if aligned else None
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        launched = plan.kernel[(plan.programs,)](
            x_TD, weight_D, out, rstd, *plan.head, eps, *plan.tail, **plan.options
        )
        if aligned:
            plan.compiled[key] = launched
        return
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # private to Triton; a public low-overhead launch API in Triton would
    # replace them.
    compiled.run(
        plan.programs,
        1,
        1,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,  # no launch metadata or hooks
        None,
        None,
        *addresses,
        *plan.head,
        eps,
        *plan.tail,
    )


def _block_launch(d: int, lanes: int, rows: int):
    """``(rows per program, warps, maxnreg)`` of ``_forward_block_kernel`` for
    ``rows`` rows of D columns, or None where another kernel runs."""
    if lanes != 32:
        return None
    if d in (128, 256):
        return next(
            ((bm, nw, mr) for n, bm, nw, mr in BLOCK_FORWARD_LAUNCH if rows <= n),
            None,
        )
    wide = WIDE_FORWARD_LAUNCH.get(d)
    if wide is None or not wide[0] < rows <= wide[1]:
        return None
    return wide[2:]


def _row_layout(chunks: int, warps: int):
    """``_backward_kernel``'s layout of ``chunks`` chunks of 128 columns:
    16-byte vectors per thread where the piece has that many columns per
    thread (replicated over the warps below one column per thread)."""
    per_thread = chunks * 4 // warps
    if per_thread >= 8:
        return gl.BlockedLayout([1, 8], [2, 16], [warps, 1], [1, 0])
    if per_thread >= 4:
        return gl.BlockedLayout([1, 4], [1, 32], [warps, 1], [1, 0])
    rows = max(1, min(chunks, warps))
    return gl.BlockedLayout(
        [1, max(1, per_thread)], [1, 32], [rows, warps // rows], [1, 0]
    )


def _chain_layout(chunks: int, warps: int):
    """One (lane, e) chain of ``chunks`` chunks per thread: column t of each
    chunk (``128 / (32 warps)`` columns per thread below 4 warps,
    replicated above)."""
    return gl.BlockedLayout([chunks, max(1, 4 // warps)], [1, 32], [1, warps], [0, 1])


def _lane_layout(chunks: int, warps: int):
    """``[chunks, lanes, 4]`` in ATen's lanes: thread (warp y, lane x) holds
    lane ``x + 32 y``'s 4 columns of each chunk."""
    return gl.BlockedLayout([chunks, 1, 4], [1, 32, 1], [1, warps, 1], [2, 1, 0])


def _pieces(chunks: int) -> tuple[int, int]:
    """``(NA, NB)``: a row's chunks as a power of 2 and the rest rounded up
    to one (0 if none)."""
    na = 1 << (chunks.bit_length() - 1)
    nb = triton.next_power_of_2(chunks - na) if chunks > na else 0
    return na, nb


def _programs_per_sm(d: int, lanes: int) -> int:
    """The backward kernels' programs per SM as compiled at D (registers;
    measured on GB300 at the model dims)."""
    if lanes > 32:
        return 1
    if d < SHARED_FROM:
        return 16
    return 8 if d == SHARED_FROM else 4 if d <= 2560 else 3 if d <= 3072 else 2


def _chains_per_program(n: int, stride: int, slots: int) -> int:
    """4 (a program folds a CTA warp's 4 accumulators) unless 1 takes less
    time: waves of programs times each program's rows plus a start-up of
    about 10 rows (measured on GB300)."""
    rows = n / (4 * stride)
    cost4 = triton.cdiv(stride, slots) * (4 * rows + 10)
    cost1 = triton.cdiv(4 * stride, slots) * (rows + 10)
    return 4 if cost4 <= cost1 else 1


def backward(grad_TD, x_TD, weight_D, rstd_R):
    """``(grad_x_TD, grad_weight_D)`` for ``forward``'s output gradient
    ``grad_TD`` (contiguous, ``x_TD``'s shape)."""
    d = x_TD.shape[-1]
    dev = x_TD.device
    num_rows, num_heads, stride_t, stride_h = _layout(x_TD)
    lanes = row_sum_order.config(num_rows, d, element_size=4).lanes
    if d in (128, 256) and lanes == 32:
        return _backward_small(grad_TD, x_TD, weight_D, rstd_R, lanes)
    chunk = 4 * lanes
    na, nb = _pieces(triton.cdiv(d, chunk))
    if lanes == 32 and d >= SHARED_FROM:
        warps = 2 if d == SHARED_FROM else 4
        layouts = dict(
            DLA=_row_layout(na, warps),
            DLB=_row_layout(max(nb, 1), warps),
            CLA=_chain_layout(na, warps),
            CLB=_chain_layout(max(nb, 1), warps),
            QL=gl.BlockedLayout([1, 4], [32, 1], [warps, 1], [1, 0]),
        )
        kernel = _backward_kernel
    else:
        warps = lanes // 32
        layouts = dict(
            LANES=lanes,
            DLA=_lane_layout(na, warps),
            DLB=_lane_layout(max(nb, 1), warps),
        )
        kernel = _backward_lane_kernel
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    slots = sms * _programs_per_sm(d, lanes)
    grad_x = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=dev)
    pieces = row_pieces(num_rows, d, element_size=4)
    # One row piece: the last step rounds into the weight's dtype as it stores.
    sums = torch.empty(
        1, d, device=dev, dtype=torch.float32 if len(pieces) > 1 else weight_D.dtype
    )
    for k, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, d, dev)
        # Below SHARED_FROM the weight's sums have few columns and many CTAs:
        # the fold kernels, as _weight_grad_kernel is slower there.
        cpp = _chains_per_program(n, stride, slots) if d >= SHARED_FROM else 1
        acc = torch.empty(4 * stride // cpp, d, device=dev, dtype=torch.float32)
        kernel[(4 * stride // cpp,)](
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
            NA=na,
            NB=nb,
            PL=gl.BlockedLayout([1], [32], [warps], [0]),
            CPP=cpp,
            EVEN=d == (na + nb) * chunk,
            num_warps=warps,
            **layouts,
            **_OPTIONS,
        )
        if cpp == 4:
            cb, unroll = WEIGHT_GRAD_LAUNCH
            _weight_grad_kernel[(triton.cdiv(d, cb),)](
                acc,
                sums,
                ctas,
                d,
                BH=height,
                CB=cb,
                UNROLL=unroll,
                ACCUMULATE=k > 0,
                num_warps=1,
                **_OPTIONS,
            )
        else:
            part = partials(1, d, height, ctas, dev)
            _fold_kernel[(triton.cdiv(d, FOLD_COLUMNS), ctas)](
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


def _backward_small(grad_TD, x_TD, weight_D, rstd_R, lanes):
    """``backward`` for small D: one pass that reads x and dy once."""
    d = x_TD.shape[-1]
    dev = x_TD.device
    num_rows, num_heads, stride_t, stride_h = _layout(x_TD)
    grad_x = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=dev)
    pieces = row_pieces(num_rows, d, element_size=4)
    # One row piece: the last step rounds into the weight's dtype as it stores.
    sums = torch.empty(
        1, d, device=dev, dtype=torch.float32 if len(pieces) > 1 else weight_D.dtype
    )
    for k, (row0, n) in enumerate(pieces):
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
