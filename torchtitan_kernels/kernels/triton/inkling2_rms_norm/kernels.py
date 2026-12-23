# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``inkling2_rms_norm`` that match its native reference
bit for bit on the validated environment below.

Native (eager) runs one ATen kernel per op in fp32: ``xf = fp32(x)`` (``x``
itself if fp32), ``fl(xf * xf)``, a mean over D (ATen's row sum times its
mean factor), ``+ eps``, ``rsqrt``, ``xn = fl(xf * rstd)``, ``fl(w * xn)``
and a cast to x's dtype. Its autograd runs the same ops' backward formulas,
one kernel each, with ``dy`` the output gradient (cast to fp32):

- ``g = fl(dy * w)``, the input gradient of ``w * xn``;
- ``gr`` = ATen's row sum of ``fl(g * xf)`` (the mul's ``sum_to_size`` onto
  rstd), then rsqrt's ``fl(fl(-0.5 * gr) * fl(fl(rstd * rstd) * rstd))``,
  and the mean's ``c = fl(. * fl(1 / D))`` (ATen divides by a scalar with
  its reciprocal);
- ``xf``'s gradient as two terms, the product's ``fl(g * rstd)`` and then
  the square's ``fl(c * fl(2 * xf))``. A bf16 x's cast adds them in fp32 and
  rounds once; an fp32 x is ``xf`` itself, so autograd adds each term, in
  that order, to what x's other uses passed before. ``backward`` returns
  them as two tensors for an fp32 x (``__init__.py`` hands autograd both).
- ``dw`` = ATen's sum over rows of ``fl(dy * xn)``, in fp32: autograd casts
  it to the weight's gradient dtype (w's dtype, or its ``grad_dtype``: fp32
  for FSDP2's mixed-precision bf16 parameters, so no bf16 rounding there).

These kernels:

- forward (``_forward_row_kernel``): one program per row reads the whole row
  into registers at once (every load in flight), adds its squares in ATen's
  row order (``kernels/triton/row_sum_order.py``: each lane's accumulators
  chunk by chunk, an in-thread cumsum over the chunk axis), keeps its rstd
  for the backward and writes the output from the registers. Where a row
  doesn't fit in registers, and for long rows at the row counts in
  ``ROW_SKIP``, ``_forward_kernel`` runs instead: one program per block
  of rows adds the squares chunk by chunk in a loop, then writes the output
  from a second read of the rows (from L2).
- backward (``_backward_chain_kernel``): one pass, with one program per
  accumulator of ATen's column sum of the weight's products (CTA z, warp y,
  accumulator i; ``kernels/triton/column_sum_order.py``), visiting its rows
  in order with the next row's loads in flight. A row is held in ATen's row
  layout (each lane's columns, chunk by chunk, within the thread), so its
  row sum is in-thread cumsums (Triton 3.9 runs them in order; the bitwise
  tests guard this) plus the lane trees, and the accumulator for the whole
  row stays in registers. ``_fold_kernel`` then adds each CTA's
  accumulators as ``store_partials`` does, and ``_combine`` runs the
  column-sum module's last step (the same order) with a software-pipelined
  launch.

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
from triton.language.extra.cuda import libdevice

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
# _forward_kernel's (rows per program, warps, chunks unrolled) by (lanes per
# row, x's element size); other layouts (fewer than 16 rows) take one row per
# program. A row per program with 4 warps (fp32) or 2 (bf16) was the fastest
# at D = 2304 and 4608 from 16k rows, up to 1.35x faster than 4 rows.
FORWARD_LAUNCH = {
    (32, 4): (1, 4, 2),
    (32, 2): (1, 2, 2),
    (512, 4): (1, 8, 4),
    (512, 2): (1, 8, 4),
}
# _forward_row_kernel: at most this many values of a row per thread (x's,
# and as many of the weight's), with 2 columns of each chunk per thread (2
# warps per 32 lanes: 1.2x to 1.7x faster than 4 columns at 16 to 256 rows;
# one row per program was at least as fast as 2 or 4 from 16 to 64k rows),
# 4 from this many lanes per row (2 rows or fewer). Rows of more than this
# many chunks run _forward_kernel at these row counts (both ends included)
# by x's element size: there the row kernel, at 8 (fp32) or 10 (bf16)
# programs per SM for want of registers, was up to 1.06x slower than
# _forward_kernel's one wave of 16 (fp32) or 32 (bf16) programs per SM
# (D = 4608 on GB300's 152 SMs).
ROW_MAX_ELEMENTS = 72
ROW_V4_FROM_LANES = 256
ROW_SKIP_FROM_CHUNKS = 18
ROW_SKIP = {4: (1280, 2432), 2: (2432, 4864)}
# The backward's chain kernel: at most this many chunks of a row per group
# (warp). 16 (groups of 9 chunks at D = 2304 and 4608) was 1.1x to 1.4x
# faster than 8, 32, and than a row pass plus a column-sum pass, at 4k to 64k
# rows.
CHAIN_CHUNKS = 16
# Columns per program and warps of the weight gradient's fold kernel.
FOLD_COLUMNS = 128
FOLD_WARPS = 4
# (columns per program, loads of 4 per stage, stages) of the dW combine.
FINAL_LAUNCH = (2, 8, 4)
# From this D the forward keeps x in L2 for its second read and streams the
# output past it.
_CACHE_HINTS_FROM = 2048
# ATen's reduction block, at most.
_MAX_THREADS = 512
# No fma contraction, and libdevice's rsqrt without flushing denormals: with
# eps = 0, a row below about 1e-19 has a denormal mean, whose rsqrt native
# keeps finite.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_layout(num_rows: int, d: int) -> tuple[int, int] | None:
    """``(lanes, warps)`` of ATen's sum over D of a contiguous fp32
    ``[num_rows, d]``, or None where these kernels don't model it. From 16
    rows ``row_sum_order.config`` gives it (32 lanes, or 16 warps of 32 for
    a long row); with fewer rows ATen widens a row to 64 to 512 lanes in one
    halving tree, modeled here while the row isn't split across warps."""
    if num_rows >= row_sum_order.MIN_ROWS:
        config = row_sum_order.config(num_rows, d, element_size=4)
        return None if config is None else (config.lanes, config.warps)
    if num_rows < 1 or d % 4 or d < 128:
        return None
    # setReduceConfig, over 16-byte vectors along the row (as row_sum_order).
    vectors = d // 4
    d0 = _last_pow2(vectors) if vectors < _MAX_THREADS else _MAX_THREADS
    height = min(_last_pow2(num_rows), _MAX_THREADS // min(d0, 32))
    width = min(d0, _MAX_THREADS // height)
    if -(-d // width) >= min(16 * height, 256):
        return None  # the row's warps split it
    return width, 1


def covers(x_TD: torch.Tensor, weight_D: torch.Tensor) -> bool:
    """Whether these kernels take the inputs: an fp32 or bf16 ``x_TD``
    ``[T, D]`` with unit stride over D (rows at any stride), with T >= 1 and
    D that ``row_layout`` models (a multiple of 4 from 128 to 16384; up to
    where ATen splits a row across warps below 16 rows), and a contiguous
    fp32 or bf16 ``weight_D`` ``[D]``."""
    if not (
        x_TD.dtype in (torch.float32, torch.bfloat16)
        and x_TD.dim() == 2
        and x_TD.stride(-1) == 1
        and weight_D.dtype in (torch.float32, torch.bfloat16)
        and weight_D.shape == (x_TD.shape[-1],)
        and weight_D.is_contiguous()
    ):
        return False
    return row_layout(*x_TD.shape) is not None


@triton.jit
def _row_sum(acc, BM: tl.constexpr, L: tl.constexpr, WARPS: tl.constexpr):
    # [BM, 4 L] accumulators -> [BM] row sums in ATen's order
    return lane_tree(lane_chain(acc, BM, L, 4), BM, L, WARPS)


@triton.jit
def _forward_kernel(
    X,
    W,
    Y,
    RSTD,
    R,
    stride_x,
    factor,
    eps,
    D: tl.constexpr,
    L: tl.constexpr,
    WARPS: tl.constexpr,
    BM: tl.constexpr,
    U: tl.constexpr,
    OB: tl.constexpr,
    HINTS: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < R
    x_row = rows.to(tl.int64)[:, None] * stride_x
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
    rstd = libdevice.rsqrt(_row_sum(acc, BM, L, WARPS) * factor + eps)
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
        w = tl.load(W + cols, mask=cols < D, other=0.0).to(tl.float32)
        y = w[None, :] * (x.to(tl.float32) * rstd)
        tl.store(
            Y + y_row + cols[None, :],
            y.to(Y.dtype.element_ty),
            mask=mask,
            cache_modifier=".cs" if HINTS else "",
        )


@triton.jit
def _f32_again(x):
    # x in fp32 for its second use: a bf16 x converted another way (the
    # same bits), so the compiler keeps the bf16 values (half the registers)
    # between the uses
    if x.dtype == tl.bfloat16:
        bits = x.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
        y = bits.to(tl.float32, bitcast=True)
    else:
        y = x
    return y


@triton.jit
def _forward_row_kernel(
    X,
    W,
    Y,
    RSTD,
    stride_x,
    factor,
    eps,
    D: tl.constexpr,
    L: tl.constexpr,
    WARPS: tl.constexpr,
    NA: tl.constexpr,
    NB: tl.constexpr,
    V: tl.constexpr,
):
    # One row per program, read once into registers as [chunk, lane, 4 / V,
    # V]: chunk c holds columns 4 L c + 4 l + e (lane l's accumulator e), in
    # pieces of NA and NB chunks, with the chunk axis within the thread (V
    # columns of each chunk per thread), so all of the row's loads are in
    # flight at once, in-thread cumsums add each accumulator's chunks in
    # order, and the output is written from the registers.
    C: tl.constexpr = 4 * L
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_x
    y_row = Y + row * D
    lane = (
        tl.arange(0, L)[None, :, None, None] * 4
        + tl.arange(0, 4 // V)[None, None, :, None] * V
        + tl.arange(0, V)[None, None, None, :]
    )
    c_a = tl.arange(0, NA)[:, None, None, None]
    col_a = c_a * C + lane
    m_a = col_a < D
    x_a = tl.load(x_row + col_a, mask=m_a, other=0.0)
    w_a = tl.load(W + col_a, mask=m_a, other=0.0)
    xf_a = x_a.to(tl.float32)
    # columns past D load 0, which leaves an accumulator unchanged; the
    # first chunk's square is the accumulator's first add (+0 + x^2 = x^2)
    acc = tl.cumsum(xf_a * xf_a, axis=0)
    acc = tl.sum(tl.where(c_a == NA - 1, acc, -0.0), axis=0)
    if NB > 0:
        c_b = tl.arange(0, NB)[:, None, None, None]
        col_b = (NA + c_b) * C + lane
        m_b = col_b < D
        x_b = tl.load(x_row + col_b, mask=m_b, other=0.0)
        w_b = tl.load(W + col_b, mask=m_b, other=0.0)
        xf_b = x_b.to(tl.float32)
        v_b = xf_b * xf_b
        acc = tl.cumsum(tl.where(c_b == 0, acc[None] + v_b, v_b), axis=0)
        acc = tl.sum(tl.where(c_b == NB - 1, acc, -0.0), axis=0)
    rstd = libdevice.rsqrt(
        _row_sum(tl.reshape(acc, [1, C]), 1, L, WARPS) * factor + eps
    )
    tl.store(RSTD + row + tl.arange(0, 1), rstd)
    y_a = w_a.to(tl.float32) * (_f32_again(x_a) * rstd)
    tl.store(y_row + col_a, y_a.to(Y.dtype.element_ty), mask=m_a)
    if NB > 0:
        y_b = w_b.to(tl.float32) * (_f32_again(x_b) * rstd)
        tl.store(y_row + col_b, y_b.to(Y.dtype.element_ty), mask=m_b)


@triton.jit
def _chain_load(DY, X, RSTD, r, ok, stride_x, col_a, m_a, col_b, m_b, D, NB):
    # Row r of x and dy at the chain kernel's columns (zeros where not ok),
    # and its rstd.
    x_row = r * stride_x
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


@triton.jit
def _store_input_grad(DX, DX_SQUARE, off, m, g, xf, rstd, c, SPLIT: tl.constexpr):
    # xf's gradient terms: the product's fl(g * rstd), then the square's
    # fl(c * fl(2 * xf)); as two fp32 tensors (SPLIT), else added and cast
    if SPLIT:
        tl.store(DX + off, g * rstd, mask=m)
        tl.store(DX_SQUARE + off, c * (2.0 * xf), mask=m)
    else:
        tl.store(DX + off, (g * rstd + c * (2.0 * xf)).to(DX.dtype.element_ty), mask=m)


@triton.jit
def _backward_chain_kernel(
    DY,
    X,
    W,
    RSTD,
    DX,
    DX_SQUARE,
    ACC,
    row0,
    n,
    stride_x,
    stride,
    inv_d,
    D: tl.constexpr,
    L: tl.constexpr,
    WARPS: tl.constexpr,
    G: tl.constexpr,
    NA: tl.constexpr,
    NB: tl.constexpr,
    BH: tl.constexpr,
    SPLIT: tl.constexpr,
):
    # Program p is accumulator i of warp y of CTA z in ATen's column sum of
    # the weight's products (p = (z * BH + y) * 4 + i): it visits the piece's
    # rows y + z * BH + (4 j + i) * stride in order, writes each row's input
    # gradient and adds its products into ACC[p]. A row is held in ATen's row
    # layout: lane l holds columns 4 L c + 4 l + e (e < 4) of chunk c, group g
    # (a warp, or with L > 32 the whole row) the chunks [g S, (g + 1) S) in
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
    w_a = tl.load(W + col_a, mask=m_a, other=0.0).to(tl.float32)
    w_b = tl.load(W + col_b, mask=m_b, other=0.0).to(tl.float32)
    acc_a = tl.zeros(col_a.shape, tl.float32)
    acc_b = tl.zeros(col_b.shape, tl.float32)
    first = (y + z * BH + i * stride).to(tl.int64)
    end = row0 + n
    r = row0 + first
    x_a, dy_a, x_b, dy_b, rstd = _chain_load(
        DY, X, RSTD, r, r < end, stride_x, col_a, m_a, col_b, m_b, D, NB
    )
    for _ in range(0, tl.cdiv(n - first, 4 * stride)):
        rn = r + 4 * stride
        nx_a, ndy_a, nx_b, ndy_b, nrstd = _chain_load(
            DY, X, RSTD, rn, rn < end, stride_x, col_a, m_a, col_b, m_b, D, NB
        )
        xf_a = x_a.to(tl.float32)
        dyf_a = dy_a.to(tl.float32)
        g_a = dyf_a * w_a
        v_a = g_a * xf_a
        if NB > 0:
            xf_b = x_b.to(tl.float32)
            dyf_b = dy_b.to(tl.float32)
            g_b = dyf_b * w_b
            v_b = g_b * xf_b
        else:
            v_b = v_a
        ends = _segment_ends(v_a, c_a, v_b, c_b, seg, 0.0, 0, NA, NB)
        for s in tl.static_range(1, G):
            carry = tl.sum(tl.where(seg3 == s - 1, ends, -0.0), axis=0)[None, None]
            ends = _segment_ends(v_a, c_a, v_b, c_b, seg, carry, s, NA, NB)
        row = tl.sum(tl.where(seg3 == G - 1, ends, -0.0), axis=0)
        gr = lane_tree(lane_chain(tl.reshape(row, [1, R]), 1, L, 4), 1, L, WARPS)
        c = ((-0.5 * gr) * ((rstd * rstd) * rstd)) * inv_d
        dy_row = r * D
        _store_input_grad(DX, DX_SQUARE, dy_row + col_a, m_a, g_a, xf_a, rstd, c, SPLIT)
        acc_a += dyf_a * (xf_a * rstd)
        if NB > 0:
            _store_input_grad(
                DX, DX_SQUARE, dy_row + col_b, m_b, g_b, xf_b, rstd, c, SPLIT
            )
            acc_b += dyf_b * (xf_b * rstd)
        x_a, dy_a, x_b, dy_b, rstd = nx_a, ndy_a, nx_b, ndy_b, nrstd
        r = rn
    out = ACC + p.to(tl.int64) * D
    tl.store(out + col_a, acc_a, mask=m_a)
    if NB > 0:
        tl.store(out + col_b, acc_b, mask=m_b)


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


def _combine(part, out, ctas, *, accumulate: bool):
    """``column_sum_order.combine`` (the same order) with a launch tuned for
    long chains: ``part`` (a one-sum ``partials``) into ``out`` (``[C]``)."""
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


def _out_block(d: int, rows: int, warps: int) -> int:
    """Columns per step of the forward's output loop: up to about 16 elements
    per thread, a power of two that divides D where one does."""
    block = 128
    while block < d and d % (2 * block) == 0 and rows * 2 * block <= 512 * warps:
        block *= 2
    return block


def _row_columns(num_rows: int, d: int, lanes: int, element_size: int) -> int | None:
    """Columns per thread of each chunk (V) of ``_forward_row_kernel``, or
    None where ``_forward_kernel`` (the two-pass kernel) runs."""
    chunks = _row_chunks(d, lanes)
    v = 4 if lanes >= ROW_V4_FROM_LANES else 2
    if sum(chunks) * v > ROW_MAX_ELEMENTS:
        return None
    lo, hi = ROW_SKIP[element_size]
    if sum(chunks) > ROW_SKIP_FROM_CHUNKS and lo <= num_rows <= hi:
        return None
    return v


def _row_chunks(d: int, lanes: int) -> tuple[int, int]:
    """``(NA, NB)``: a row's chunks of ``4 * lanes`` columns in two pieces, a
    power of 2 and (padded to) the next power of 2 of the rest."""
    chunks = triton.cdiv(d, 4 * lanes)
    na = _last_pow2(chunks)
    return na, triton.next_power_of_2(chunks - na) if chunks > na else 0


def forward(x_TD, weight_D, *, eps: float):
    """``(out_TD, rstd_T)``: the output (contiguous, ``x_TD``'s dtype) and each
    row's fp32 rstd, for the backward."""
    num_rows, d = x_TD.shape
    lanes, warps_per_row = row_layout(num_rows, d)
    out = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=x_TD.device)
    rstd = torch.empty(num_rows, dtype=torch.float32, device=x_TD.device)
    v = _row_columns(num_rows, d, lanes, x_TD.element_size())
    if v is not None:
        na, nb = _row_chunks(d, lanes)
        _forward_row_kernel[(num_rows,)](
            x_TD,
            weight_D,
            out,
            rstd,
            x_TD.stride(0),
            row_sum_order.mean_factor(num_rows, d),
            eps,
            D=d,
            L=lanes,
            WARPS=warps_per_row,
            NA=na,
            NB=nb,
            V=v,
            num_warps=lanes // 32 * (4 // v),
            **_OPTIONS,
        )
        return out, rstd
    rows, warps, unroll = FORWARD_LAUNCH.get(
        (lanes, x_TD.element_size()), (1, max(4, lanes // 32), 1)
    )
    steps = triton.cdiv(d, 4 * lanes)
    while steps % unroll:
        unroll //= 2
    _forward_kernel[(triton.cdiv(num_rows, rows),)](
        x_TD,
        weight_D,
        out,
        rstd,
        num_rows,
        x_TD.stride(0),
        row_sum_order.mean_factor(num_rows, d),
        eps,
        D=d,
        L=lanes,
        WARPS=warps_per_row,
        BM=rows,
        U=unroll,
        OB=_out_block(d, rows, warps),
        HINTS=d >= _CACHE_HINTS_FROM,
        num_warps=warps,
        **_OPTIONS,
    )
    return out, rstd


def _chain_layout(d: int, lanes: int) -> tuple[int, int, int, int]:
    """``(G, NA, NB, num_warps)`` of ``_backward_chain_kernel``: the row's
    chunks of ``4 * lanes`` columns over ``G`` groups of ``lanes`` lanes (a
    warp at 32 lanes), in pieces of NA and NB chunks per group."""
    chunks = triton.cdiv(d, 4 * lanes)
    groups = 1
    while triton.cdiv(chunks, groups) > CHAIN_CHUNKS and lanes == 32:
        groups *= 2
    s = triton.cdiv(chunks, groups)
    na = 1 << (s.bit_length() - 1)
    nb = triton.next_power_of_2(s - na) if s > na else 0
    return groups, na, nb, max(1, groups * lanes // 32)


def backward(grad_TD, x_TD, weight_D, rstd_T):
    """``x_TD``'s gradient, then ``weight_D``'s, for ``forward``'s output
    gradient ``grad_TD`` (contiguous, ``x_TD``'s shape). For an fp32 ``x_TD``
    its gradient is two fp32 terms, the product's and then the square's
    (``(grad_x_mul, grad_x_square, grad_weight)``); for a bf16 one, their
    sum rounded once (``(grad_x, grad_weight)``). ``grad_weight`` is fp32,
    as native's sum is; autograd casts it to the weight's gradient dtype."""
    num_rows, d = x_TD.shape
    dev = x_TD.device
    split = x_TD.dtype == torch.float32
    lanes, warps_per_row = row_layout(num_rows, d)
    groups, na, nb, warps = _chain_layout(d, lanes)
    grad_x = torch.empty(x_TD.shape, dtype=x_TD.dtype, device=dev)
    grad_x_square = torch.empty_like(grad_x) if split else grad_x
    grad_weight = torch.empty(d, device=dev, dtype=torch.float32)
    for k, (row0, n) in enumerate(row_pieces(num_rows, d, element_size=4)):
        height, ctas, stride = column_sum_config(n, d, dev)
        acc = torch.empty(ctas * height * 4, d, device=dev, dtype=torch.float32)
        _backward_chain_kernel[(ctas * height * 4,)](
            grad_TD,
            x_TD,
            weight_D,
            rstd_T,
            grad_x,
            grad_x_square,
            acc,
            row0,
            n,
            x_TD.stride(0),
            stride,
            # ATen's fp32 reciprocal of D, fp32(1) / fp32(D)
            row_sum_order.mean_factor(1, d),
            D=d,
            L=lanes,
            WARPS=warps_per_row,
            G=groups,
            NA=na,
            NB=nb,
            BH=height,
            SPLIT=split,
            num_warps=warps,
            **_OPTIONS,
        )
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
        _combine(part, grad_weight, ctas, accumulate=k > 0)
    if split:
        return grad_x, grad_x_square, grad_weight
    return grad_x, grad_weight
