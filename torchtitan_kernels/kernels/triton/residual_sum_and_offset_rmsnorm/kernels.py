# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``residual_sum_and_offset_rmsnorm`` that match its
native reference bit for bit on the validated environment below.

Native computes ``h = residual + delta`` (bf16), then in fp32
``x = h.float()``, ``variance = x.pow(2).mean(-1)``, ``x * rsqrt(variance +
eps)`` and ``(1 + weight.float()) * x_normed``, cast to bf16. Its two
reductions over D (the mean square, and the backward's sum for the rsqrt)
are ATen's row reductions (``kernels/triton/row_sum_order.py``); the weight
gradient sums the fp32 product ``grad.float() * x_normed`` over T in ATen's
column order (``kernels/triton/column_sum_order.py``) and casts it to bf16.
These kernels hold each row in registers:

- forward: one pass per row; writes ``h``, ``rstd`` (saved) and the output.
  Each thread holds the columns of its lane of ATen's row order and adds
  them chunk by chunk with an in-thread ``tl.cumsum`` (Triton 3.9 runs it
  sequentially; the bitwise tests guard this). A long row's chunks split
  over warps, each warp's chains continuing from the previous warp's ends.
- backward: one pass per row, rereading the reduction's chunks from cache in
  ATen's order; the rsqrt's gradient, then the input gradient.
  With many rows (an accumulator program per SM or more, with 4 rows each or
  more) the pass visits them in the column sum's order, one program per
  accumulator of ATen's (CTA z, warp y, accumulator i), and keeps its running
  sum of the weight's product over its rows; L2 prefetches the program's
  next row while it works on this one (``cp.async.bulk.prefetch``, no
  registers). A small kernel reduces each CTA's accumulators, and a last one
  adds the CTAs as the column-sum module's ``combine`` does, storing the
  weight's dtype; both start as programmatic dependent launches, waiting on
  the kernel before (``gdc_wait``), so their launch overlaps its end.
  At D = 5120 and 8192 that pass is ``_backward_chain_kernel``: it holds
  each row in the forward's layout, so the rsqrt's gradient adds in-thread
  chains instead of rereading the row, and it loads the next row of its
  accumulator before this row's work.
  Otherwise each program takes one row, and a second kernel recomputes the
  products in the column sum's order.

Every op rounds as native's does (no fma contraction; libdevice's rsqrt,
compiled without flushing denormals, ``enable_reflect_ftz=False``):

- forward: ``rstd = rsqrt(sum(x * x) * mean_factor + eps)``,
  ``out = bf16((1 + w) * (x * rstd))``;
- backward: ``s = sum((g * (1 + w)) * x)``,
  ``coef = ((s * -0.5) * ((rstd * rstd) * rstd)) * fl(1 / D)``,
  ``grad_in = bf16(grad_h + bf16((g * (1 + w)) * rstd + coef * (x * 2)))``,
  and the weight's product ``g * (x * rstd)``.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait, libdevice

from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine_partials,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree

# Launch shapes, tuned on GB300; they don't change the bits.
# A row's values per warp, by ATen's lanes per row (warps: a power of 2).
_ROW_VALUES_PER_WARP = {32: 1024, 512: 2048}
_CHUNK_UNROLL = 4  # reduction chunks in flight
_COLUMNS = 128  # columns per program of the weight gradient's other kernels
# The one-pass backward takes at least one accumulator program per SM, each
# with this many rows; with fewer, the two-pass backward is faster.
_MIN_ROWS_PER_ACCUMULATOR = 4
# Most of a row's reduction chunks per warp in the forward; longer rows
# spread over more warps (32 was slower at D = 4096, 16 at D = 5120).
_CHUNKS_PER_WARP = 24
# The one-pass backward runs _backward_chain_kernel at these D (faster there):
# (warps splitting a row's chunks, num_warps, keep 1 + w in registers, load
# grad_h with the next row).
_CHAIN_LAUNCH = {5120: (4, 4, False, False), 8192: (1, 8, True, True)}
# The weight gradient's last step (_combine_kernel): chains per load in
# flight, as the column-sum module's.
_COMBINE_UNROLL = 16
# The one-pass _backward_kernel's options by D (FIXED_OFFSETS, LATE_GRAD_H,
# register cap so 4 programs fit an SM, or None); others take neither.
_ONE_PASS = {
    1024: (True, True, None),
    2560: (True, True, 128),
    3072: (True, False, None),
    4096: (True, True, 128),
}
# No fma contraction, and libdevice's rsqrt without flushing denormals: with
# eps = 0, a row below about 1e-19 has a denormal mean, whose rsqrt native
# keeps finite.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


# Thread 0 asks L2 for $2 bytes from address $1 (16-byte aligned, a multiple
# of 16 bytes), without waiting; no registers hold the data.
_PREFETCH_L2 = tl.constexpr(
    "{ .reg .pred p; .reg .b32 t; mov.u32 t, %tid.x; setp.eq.u32 p, t, 0; "
    "@p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }"
)


@triton.jit
def _prefetch_l2(ptr, nbytes):
    return tl.inline_asm_elementwise(
        _PREFETCH_L2, "=r,l,r", [ptr, nbytes], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _load_f32(PTR, offs, mask):
    return tl.load(PTR + offs, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _chain(
    v_a,
    c_a,
    v_b,
    c_b,
    seg,
    carry,
    s,
    NA: tl.constexpr,
    NB: tl.constexpr,
    CARRY: tl.constexpr,
):
    # [WARPS, LANES, 4]: the ends of each warp's segment of ATen's accumulator
    # chains, over its pieces a then b in order (axis 0, within each thread);
    # with CARRY, warp s's chains start from carry.
    if CARRY:
        v_a = tl.where((seg == s) & (c_a == 0), carry + v_a, v_a)
    acc = tl.sum(tl.where(c_a == NA - 1, tl.cumsum(v_a, axis=0), -0.0), axis=0)
    if NB > 0:
        v_b = tl.where(c_b == 0, acc[None] + v_b, v_b)
        acc = tl.sum(tl.where(c_b == NB - 1, tl.cumsum(v_b, axis=0), -0.0), axis=0)
    return acc


@triton.jit
def _forward_kernel(
    RES,
    DELTA,
    W,
    H,
    OUT,
    RSTD,
    mean_factor,
    eps,
    D: tl.constexpr,
    NA: tl.constexpr,
    NB: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
):
    # One row per program, held in registers. ATen's lane l holds columns
    # 4 * LANES * c + 4 * l + e (e < 4) of chunk c, so the row is a
    # [chunks, WARPS, LANES, 4] tensor whose chunk axis is within the thread:
    # warp w holds chunks [w * S, (w + 1) * S) in pieces of NA and NB
    # (S = NA + NB; columns past D load 0 and add +0 at the chains' ends).
    # Each lane's 4 accumulators add their chunks in order by an in-thread
    # cumsum, in WARPS rounds: round s restarts warp s's chains from warp
    # s - 1's ends. Selecting one warp's or chunk's values by a sum with -0.0
    # elsewhere is exact.
    R: tl.constexpr = 4 * LANES
    S: tl.constexpr = NA + NB
    row = tl.program_id(0)
    base = row.to(tl.int64) * D
    seg = tl.arange(0, WARPS)[None, :, None, None]
    seg3 = tl.arange(0, WARPS)[:, None, None]
    lane = tl.arange(0, LANES)[None, None, :, None] * 4
    lane += tl.arange(0, 4)[None, None, None, :]
    c_a = tl.arange(0, NA)[:, None, None, None]
    col_a = (seg * S + c_a) * R + lane
    m_a = col_a < D
    res_a = _load_f32(RES, base + col_a, m_a)
    delta_a = _load_f32(DELTA, base + col_a, m_a)
    if NB > 0:
        c_b = tl.arange(0, NB)[:, None, None, None]
        col_b = (seg * S + NA + c_b) * R + lane
        m_b = col_b < D
        res_b = _load_f32(RES, base + col_b, m_b)
        delta_b = _load_f32(DELTA, base + col_b, m_b)
    h_a = (res_a + delta_a).to(tl.bfloat16)
    tl.store(H + base + col_a, h_a, mask=m_a)
    x_a = h_a.to(tl.float32)
    q_a = x_a * x_a
    if NB > 0:
        h_b = (res_b + delta_b).to(tl.bfloat16)
        tl.store(H + base + col_b, h_b, mask=m_b)
        x_b = h_b.to(tl.float32)
        q_b = x_b * x_b
    else:
        c_b = c_a
        q_b = q_a
    ends = _chain(q_a, c_a, q_b, c_b, seg, 0.0, 0, NA, NB, False)
    for s in tl.static_range(1, WARPS):
        carry = tl.sum(tl.where(seg3 == s - 1, ends, -0.0), axis=0)[None, None]
        ends = _chain(q_a, c_a, q_b, c_b, seg, carry, s, NA, NB, True)
    acc = tl.sum(tl.where(seg3 == WARPS - 1, ends, -0.0), axis=0)
    total = lane_tree(lane_chain(tl.reshape(acc, [1, R]), 1, LANES, 4), 1, LANES)
    rstd = libdevice.rsqrt(total * mean_factor + eps)
    tl.store(RSTD + row + tl.arange(0, 1), rstd)
    rstd = rstd[None, None, None]
    out_a = (1.0 + _load_f32(W, col_a, m_a)) * (x_a * rstd)
    tl.store(OUT + base + col_a, out_a.to(tl.bfloat16), mask=m_a)
    if NB > 0:
        out_b = (1.0 + _load_f32(W, col_b, m_b)) * (x_b * rstd)
        tl.store(OUT + base + col_b, out_b.to(tl.bfloat16), mask=m_b)


@triton.jit
def _input_grad(GRAD_IN, offs, mask, g, x, grad_h, scale, rstd, coef):
    grad_x = ((g * scale) * rstd + coef * (x * 2.0)).to(tl.bfloat16)
    grad_in = grad_h.to(tl.float32) + grad_x.to(tl.float32)
    tl.store(GRAD_IN + offs, grad_in.to(tl.bfloat16), mask=mask)


@triton.jit
def _backward_kernel(
    GRAD_OUT,
    GRAD_H,
    H,
    W,
    RSTD,
    GRAD_IN,
    ACC,
    T,
    stride,
    D: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    LANES: tl.constexpr,
    BH: tl.constexpr,
    UNROLL: tl.constexpr,
    WEIGHT: tl.constexpr,
    PREFETCH: tl.constexpr,
    FIXED_OFFSETS: tl.constexpr,
    LATE_GRAD_H: tl.constexpr,
):
    # With WEIGHT, program p is accumulator i of warp y of CTA z in ATen's
    # column sum: it visits rows y + z * BH + (4 j + i) * stride in order and
    # adds each row's weight product into ACC[p] ([ctas, BH, 4, D]); with
    # PREFETCH, L2 gets its next row while it works on this one. Otherwise
    # program p takes row p alone. A row is held as two power-of-2 pieces
    # [0, P0) and [P0, P0 + P1). The output gradient and h stay in cache for
    # the reduction's chunks; grad_h, read once, is evicted first. With
    # FIXED_OFFSETS the chunks load at constant offsets from per-row pointers
    # (fewer address instructions); with LATE_GRAD_H grad_h loads after the
    # reduction (fewer registers live during it).
    p = tl.program_id(0)
    if WEIGHT:
        first = p % (4 * BH) // 4 + p // (4 * BH) * BH + p % 4 * stride
        step = 4 * stride
    else:
        first = p
        step = T
    c_0 = tl.arange(0, P0)
    c_1 = P0 + tl.arange(0, P1)
    m_0 = c_0 < D
    m_1 = c_1 < D
    R: tl.constexpr = 4 * LANES
    lc = tl.arange(0, R)[None, :]
    acc_0 = tl.zeros([P0], tl.float32)
    acc_1 = tl.zeros([P1], tl.float32)
    for r in range(first, T, step):
        base = r.to(tl.int64) * D
        if PREFETCH:
            if r + step < T:
                nxt = (r + step).to(tl.int64) * D
                _prefetch_l2(GRAD_OUT + nxt, D * 2)
                _prefetch_l2(H + nxt, D * 2)
                _prefetch_l2(GRAD_H + nxt, D * 2)
        rstd = tl.load(RSTD + r)
        # Loaded first: the reduction's chunks reread them from cache.
        g_0 = tl.load(GRAD_OUT + base + c_0, mask=m_0, other=0.0)
        g_1 = tl.load(GRAD_OUT + base + c_1, mask=m_1, other=0.0)
        x_0 = tl.load(H + base + c_0, mask=m_0, other=0.0)
        x_1 = tl.load(H + base + c_1, mask=m_1, other=0.0)
        if not LATE_GRAD_H:
            grad_h_0 = tl.load(
                GRAD_H + base + c_0, mask=m_0, other=0.0, eviction_policy="evict_first"
            )
            grad_h_1 = tl.load(
                GRAD_H + base + c_1, mask=m_1, other=0.0, eviction_policy="evict_first"
            )
        # The rsqrt's gradient: (g * scale) . x in ATen's row order.
        s = tl.zeros([1, R], tl.float32)
        if FIXED_OFFSETS:
            pg = GRAD_OUT + base + lc
            ph = H + base + lc
            pw = W + lc
            for c0 in tl.static_range(0, D, R):
                m = c0 + lc < D
                gc = tl.load(pg + c0, mask=m, other=0.0).to(tl.float32)
                sc = 1.0 + tl.load(pw + c0, mask=m, other=0.0).to(tl.float32)
                s += (gc * sc) * tl.load(ph + c0, mask=m, other=0.0).to(tl.float32)
        else:
            for c0 in tl.range(0, D, R, loop_unroll_factor=UNROLL):
                m = c0 + lc < D
                gc = _load_f32(GRAD_OUT, base + c0 + lc, m)
                sc = 1.0 + _load_f32(W, c0 + lc, m)
                s += (gc * sc) * _load_f32(H, base + c0 + lc, m)
        coef = (
            (lane_tree(lane_chain(s, 1, LANES, 4), 1, LANES) * -0.5)
            * ((rstd * rstd) * rstd)
        ) * (1.0 / D)
        if LATE_GRAD_H:
            grad_h_0 = tl.load(
                GRAD_H + base + c_0, mask=m_0, other=0.0, eviction_policy="evict_first"
            )
            grad_h_1 = tl.load(
                GRAD_H + base + c_1, mask=m_1, other=0.0, eviction_policy="evict_first"
            )
        g_0 = g_0.to(tl.float32)
        g_1 = g_1.to(tl.float32)
        x_0 = x_0.to(tl.float32)
        x_1 = x_1.to(tl.float32)
        scale_0 = 1.0 + _load_f32(W, c_0, m_0)
        scale_1 = 1.0 + _load_f32(W, c_1, m_1)
        _input_grad(GRAD_IN, base + c_0, m_0, g_0, x_0, grad_h_0, scale_0, rstd, coef)
        _input_grad(GRAD_IN, base + c_1, m_1, g_1, x_1, grad_h_1, scale_1, rstd, coef)
        if WEIGHT:
            acc_0 += g_0 * (x_0 * rstd)
            acc_1 += g_1 * (x_1 * rstd)
    if WEIGHT:
        tl.store(ACC + p * D + c_0, acc_0, mask=m_0)
        tl.store(ACC + p * D + c_1, acc_1, mask=m_1)


@triton.jit
def _chain_load(GRAD_OUT, GRAD_H, H, r, ok, cols, m, D, EARLY_H: tl.constexpr):
    # Row r of the output gradient, h and (EARLY_H) grad_h at columns cols
    # (zeros where not ok).
    base = r * D
    g = tl.load(GRAD_OUT + base + cols, mask=m & ok, other=0.0)
    x = tl.load(H + base + cols, mask=m & ok, other=0.0)
    if EARLY_H:
        grad_h = tl.load(GRAD_H + base + cols, mask=m & ok, other=0.0)
    else:
        grad_h = g
    return g, x, grad_h


@triton.jit
def _backward_chain_kernel(
    GRAD_OUT,
    GRAD_H,
    H,
    W,
    RSTD,
    GRAD_IN,
    ACC,
    T,
    stride,
    D: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
    NA: tl.constexpr,
    NB: tl.constexpr,
    BH: tl.constexpr,
    KEEP_W: tl.constexpr,
    EARLY_H: tl.constexpr,
):
    # As _backward_kernel with WEIGHT (program p is accumulator i of warp y
    # of CTA z), holding each row in the forward's layout: lane l holds
    # columns 4 LANES c + 4 l + e of chunk c, warp w the chunks
    # [w S, (w + 1) S) in pieces of NA and NB (S = NA + NB, the chunk axis
    # within the thread), so the rsqrt's gradient sums in-thread chains
    # (_chain) instead of rereading the row. The next row's output gradient
    # and h (and with EARLY_H grad_h, else loaded when the row starts) are
    # loaded before this row's work.
    R: tl.constexpr = 4 * LANES
    S: tl.constexpr = NA + NB
    p = tl.program_id(0)
    i = p % 4
    y = (p // 4) % BH
    z = p // (4 * BH)
    seg = tl.arange(0, WARPS)[None, :, None, None]
    seg3 = tl.arange(0, WARPS)[:, None, None]
    lane = tl.arange(0, LANES)[None, None, :, None] * 4
    lane += tl.arange(0, 4)[None, None, None, :]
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
        scale_a = 1.0 + _load_f32(W, col_a, m_a)
        scale_b = 1.0 + _load_f32(W, col_b, m_b)
    acc_a = tl.zeros(col_a.shape, tl.float32)
    acc_b = tl.zeros(col_b.shape, tl.float32)
    r = (y + z * BH + i * stride).to(tl.int64)
    first = r
    ok = r < T
    g_a, x_a, grad_h_a = _chain_load(GRAD_OUT, GRAD_H, H, r, ok, col_a, m_a, D, EARLY_H)
    g_b, x_b, grad_h_b = g_a, x_a, grad_h_a
    if NB > 0:
        g_b, x_b, grad_h_b = _chain_load(
            GRAD_OUT, GRAD_H, H, r, ok, col_b, m_b, D, EARLY_H
        )
    rstd = tl.load(RSTD + r, mask=ok, other=0.0)
    for _ in range(0, tl.cdiv(T - first, 4 * stride)):
        rn = r + 4 * stride
        ok = rn < T
        ng_a, nx_a, ngh_a = _chain_load(
            GRAD_OUT, GRAD_H, H, rn, ok, col_a, m_a, D, EARLY_H
        )
        ng_b, nx_b, ngh_b = ng_a, nx_a, ngh_a
        if NB > 0:
            ng_b, nx_b, ngh_b = _chain_load(
                GRAD_OUT, GRAD_H, H, rn, ok, col_b, m_b, D, EARLY_H
            )
        nrstd = tl.load(RSTD + rn, mask=ok, other=0.0)
        base = r * D
        if not EARLY_H:
            grad_h_a = tl.load(GRAD_H + base + col_a, mask=m_a, other=0.0)
            if NB > 0:
                grad_h_b = tl.load(GRAD_H + base + col_b, mask=m_b, other=0.0)
        if not KEEP_W:
            scale_a = 1.0 + _load_f32(W, col_a, m_a)
            scale_b = 1.0 + _load_f32(W, col_b, m_b)
        gf_a = g_a.to(tl.float32)
        xf_a = x_a.to(tl.float32)
        q_a = (gf_a * scale_a) * xf_a
        if NB > 0:
            gf_b = g_b.to(tl.float32)
            xf_b = x_b.to(tl.float32)
            q_b = (gf_b * scale_b) * xf_b
        else:
            q_b = q_a
        # The chains start from +0, as ATen's accumulators do.
        ends = _chain(q_a, c_a, q_b, c_b, seg, 0.0, 0, NA, NB, True)
        for s in tl.static_range(1, WARPS):
            carry = tl.sum(tl.where(seg3 == s - 1, ends, -0.0), axis=0)[None, None]
            ends = _chain(q_a, c_a, q_b, c_b, seg, carry, s, NA, NB, True)
        acc = tl.sum(tl.where(seg3 == WARPS - 1, ends, -0.0), axis=0)
        coef = (
            (
                lane_tree(lane_chain(tl.reshape(acc, [1, R]), 1, LANES, 4), 1, LANES)
                * -0.5
            )
            * ((rstd * rstd) * rstd)
        ) * (1.0 / D)
        _input_grad(
            GRAD_IN, base + col_a, m_a, gf_a, xf_a, grad_h_a, scale_a, rstd, coef
        )
        acc_a += gf_a * (xf_a * rstd)
        if NB > 0:
            _input_grad(
                GRAD_IN, base + col_b, m_b, gf_b, xf_b, grad_h_b, scale_b, rstd, coef
            )
            acc_b += gf_b * (xf_b * rstd)
        g_a, x_a, grad_h_a, rstd = ng_a, nx_a, ngh_a, nrstd
        g_b, x_b, grad_h_b = ng_b, nx_b, ngh_b
        r = rn
    out = ACC + p.to(tl.int64) * D
    tl.store(out + col_a, acc_a, mask=m_a)
    if NB > 0:
        tl.store(out + col_b, acc_b, mask=m_b)


@triton.jit
def _fold_kernel(
    ACC, PART, part_strides, D: tl.constexpr, BH: tl.constexpr, CB: tl.constexpr
):
    # CTA z's result for its columns from its 4 * BH accumulators. Launched
    # dependent on the backward (programmatic dependent launch): waits for it.
    gdc_wait()
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    m = cmask[None, :]
    a = ACC + (z * BH + tl.arange(0, BH)[:, None]) * (4 * D) + cols[None, :]
    a0 = tl.load(a, mask=m, other=0.0)
    a1 = tl.load(a + D, mask=m, other=0.0)
    a2 = tl.load(a + 2 * D, mask=m, other=0.0)
    a3 = tl.load(a + 3 * D, mask=m, other=0.0)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@triton.jit
def _weight_partial_kernel(
    GRAD_OUT,
    H,
    RSTD,
    PART,
    T,
    stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's sum over rows of grad.float() * (x * rstd): warp y adds
    # rows y + z * BH + (4 j + i) * stride into accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r0 = start + 4 * j * stride
        r1 = r0 + stride
        r2 = r1 + stride
        r3 = r2 + stride
        m0 = (r0 < T)[:, None] & cmask[None, :]
        m1 = (r1 < T)[:, None] & cmask[None, :]
        m2 = (r2 < T)[:, None] & cmask[None, :]
        m3 = (r3 < T)[:, None] & cmask[None, :]
        o0 = r0[:, None] * D + cols[None, :]
        o1 = r1[:, None] * D + cols[None, :]
        o2 = r2[:, None] * D + cols[None, :]
        o3 = r3[:, None] * D + cols[None, :]
        g0 = _load_f32(GRAD_OUT, o0, m0)
        g1 = _load_f32(GRAD_OUT, o1, m1)
        g2 = _load_f32(GRAD_OUT, o2, m2)
        g3 = _load_f32(GRAD_OUT, o3, m3)
        x0 = _load_f32(H, o0, m0)
        x1 = _load_f32(H, o1, m1)
        x2 = _load_f32(H, o2, m2)
        x3 = _load_f32(H, o3, m3)
        s0 = tl.load(RSTD + r0, mask=r0 < T, other=0.0)[:, None]
        s1 = tl.load(RSTD + r1, mask=r1 < T, other=0.0)[:, None]
        s2 = tl.load(RSTD + r2, mask=r2 < T, other=0.0)[:, None]
        s3 = tl.load(RSTD + r3, mask=r3 < T, other=0.0)[:, None]
        # masked rows load 0: +0 products leave an accumulator unchanged
        a0 += g0 * (x0 * s0)
        a1 += g1 * (x1 * s1)
        a2 += g2 * (x2 * s2)
        a3 += g3 * (x3 * s3)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@triton.jit
def _combine_kernel(
    PART,
    OUT,
    ctas,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # The column-sum module's last step (column_sum_final_kernel, one sum):
    # OUT[cols] = the CTAs' results added in ATen's order, plus OUT with
    # ACCUMULATE; the store rounds to OUT's dtype (the weight's, with one row
    # piece). Launched dependent on the kernel writing PART: waits for it.
    gdc_wait()
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < D
    s = combine_partials(PART, ctas, cols, cmask, part_strides, BH, CB, UNROLL)
    if ACCUMULATE:
        s = tl.load(OUT + cols, mask=cmask, other=0.0) + s
    tl.store(OUT + cols, s, mask=cmask)


def covers(residual_TD, delta_TD, weight_D) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``residual_TD``
    and ``delta_TD`` [T, D] and bf16 ``weight_D`` [D], where ATen's row order
    is ``row_sum_order``'s (T >= 16, D a multiple of 4 from 128 to 16384)."""
    return (
        residual_TD.dtype == torch.bfloat16
        and delta_TD.dtype == torch.bfloat16
        and weight_D.dtype == torch.bfloat16
        and residual_TD.dim() == 2
        and delta_TD.shape == residual_TD.shape
        and weight_D.shape == (residual_TD.shape[1],)
        and row_sum_order.config(*residual_TD.shape, element_size=4) is not None
        and residual_TD.is_contiguous()
        and delta_TD.is_contiguous()
        and weight_D.is_contiguous()
    )


def _row_layout(d: int) -> dict:
    # The row's pieces, ATen's lanes, and the warps.
    p0 = 1 << (d.bit_length() - 1)
    p1 = triton.next_power_of_2(d - p0) if d > p0 else 1
    lanes = row_sum_order.config(row_sum_order.MIN_ROWS, d, 4).lanes
    warps = max(1, min(16, (p0 + p1) // _ROW_VALUES_PER_WARP[lanes]))
    return dict(
        D=d,
        P0=p0,
        P1=p1,
        LANES=lanes,
        UNROLL=_CHUNK_UNROLL,
        num_warps=1 << (warps.bit_length() - 1),
    )


def _forward_layout(d: int) -> dict:
    # The row's chunks (4 * LANES columns each) over WARPS warps per lane
    # group, at most _CHUNKS_PER_WARP each, in power-of-2 pieces.
    lanes = row_sum_order.config(row_sum_order.MIN_ROWS, d, 4).lanes
    chunks = triton.cdiv(d, 4 * lanes)
    warps = 1
    while triton.cdiv(chunks, warps) > _CHUNKS_PER_WARP:
        warps *= 2
    per_warp = triton.cdiv(chunks, warps)
    na = 1 << (per_warp.bit_length() - 1)
    nb = triton.next_power_of_2(per_warp - na) if per_warp > na else 0
    return dict(
        D=d, NA=na, NB=nb, LANES=lanes, WARPS=warps, num_warps=warps * lanes // 32
    )


def _one_pass_options(d: int) -> dict:
    fixed, late, regs = _ONE_PASS.get(d, (False, False, None))
    opts = {"FIXED_OFFSETS": fixed, "LATE_GRAD_H": late}
    return opts if regs is None else opts | {"maxnreg": regs}


def _chain_layout(d: int) -> dict:
    # _backward_chain_kernel's row layout (as _forward_layout's, the chunks
    # over the given warps) and options.
    warps, num_warps, keep_w, early_h = _CHAIN_LAUNCH[d]
    lanes = row_sum_order.config(row_sum_order.MIN_ROWS, d, 4).lanes
    per_warp = triton.cdiv(triton.cdiv(d, 4 * lanes), warps)
    na = 1 << (per_warp.bit_length() - 1)
    nb = triton.next_power_of_2(per_warp - na) if per_warp > na else 0
    return dict(
        D=d,
        LANES=lanes,
        WARPS=warps,
        NA=na,
        NB=nb,
        KEEP_W=keep_w,
        EARLY_H=early_h,
        num_warps=num_warps,
    )


def forward(residual_TD, delta_TD, weight_D, *, eps: float):
    """``(h_TD, out_TD, rstd_T)``."""
    t, d = residual_TD.shape
    h = torch.empty_like(residual_TD)
    out = torch.empty_like(residual_TD)
    rstd = torch.empty(t, device=residual_TD.device, dtype=torch.float32)
    _forward_kernel[(t,)](
        residual_TD,
        delta_TD,
        weight_D,
        h,
        out,
        rstd,
        row_sum_order.mean_factor(t, d),
        eps,
        **_forward_layout(d),
        **_OPTIONS,
    )
    return h, out, rstd


def backward(grad_out_TD, grad_h_TD, h_TD, weight_D, rstd_T):
    """``(grad_in_TD, grad_weight_D)``: the gradient of ``residual_TD`` (and
    ``delta_TD``), and of ``weight_D``."""
    t, d = h_TD.shape
    dev = h_TD.device
    grad_in = torch.empty_like(h_TD)
    layout = _row_layout(d)
    pieces = row_pieces(t, d, element_size=4)
    # With one row piece the last step stores the weight's dtype directly.
    grad_weight = torch.empty_like(weight_D)
    sums = (
        grad_weight
        if len(pieces) == 1
        else torch.empty(d, device=dev, dtype=torch.float32)
    )
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    # The L2 prefetch takes 16-byte aligned rows of a multiple of 16 bytes.
    prefetch = d % 8 == 0 and all(
        x.data_ptr() % 16 == 0 for x in (grad_out_TD, grad_h_TD, h_TD)
    )
    for k, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, d, dev)
        part = partials(1, d, height, ctas, dev)
        rows = slice(row0, row0 + n)
        accumulators = ctas * height * 4
        if accumulators >= sm_count and n >= _MIN_ROWS_PER_ACCUMULATOR * accumulators:
            acc = torch.empty(accumulators, d, device=dev, dtype=torch.float32)
            if d in _CHAIN_LAUNCH:
                _backward_chain_kernel[(accumulators,)](
                    grad_out_TD[rows],
                    grad_h_TD[rows],
                    h_TD[rows],
                    weight_D,
                    rstd_T[rows],
                    grad_in[rows],
                    acc,
                    n,
                    stride,
                    **_chain_layout(d),
                    BH=height,
                    **_OPTIONS,
                )
            else:
                _backward_kernel[(accumulators,)](
                    grad_out_TD[rows],
                    grad_h_TD[rows],
                    h_TD[rows],
                    weight_D,
                    rstd_T[rows],
                    grad_in[rows],
                    acc,
                    n,
                    stride,
                    BH=height,
                    WEIGHT=True,
                    PREFETCH=prefetch,
                    **_one_pass_options(d),
                    **layout,
                    **_OPTIONS,
                )
            _fold_kernel[(triton.cdiv(d, _COLUMNS), ctas)](
                acc,
                part,
                part.stride(),
                D=d,
                BH=height,
                CB=_COLUMNS,
                num_warps=max(1, height * _COLUMNS // 128),
                launch_pdl=True,
                **_OPTIONS,
            )
        else:
            # One program per row, then the products again in the column
            # order.
            _backward_kernel[(n,)](
                grad_out_TD[rows],
                grad_h_TD[rows],
                h_TD[rows],
                weight_D,
                rstd_T[rows],
                grad_in[rows],
                None,
                n,
                0,
                BH=1,
                WEIGHT=False,
                PREFETCH=False,
                FIXED_OFFSETS=False,
                LATE_GRAD_H=False,
                **layout,
                **_OPTIONS,
            )
            _weight_partial_kernel[(triton.cdiv(d, _COLUMNS), ctas)](
                grad_out_TD[rows],
                h_TD[rows],
                rstd_T[rows],
                part,
                n,
                stride,
                part.stride(),
                D=d,
                BH=height,
                CB=_COLUMNS,
                num_warps=max(1, height * _COLUMNS // 128),
                **_OPTIONS,
            )
        # As column_sum_order.combine: one chain per thread, narrow column
        # blocks.
        cb = min(triton.next_power_of_2(d), max(1, 32 // height), 128)
        _combine_kernel[(triton.cdiv(d, cb),)](
            part,
            sums,
            ctas,
            part.stride(),
            D=d,
            BH=height,
            CB=cb,
            UNROLL=_COMBINE_UNROLL,
            ACCUMULATE=k > 0,
            num_warps=max(1, min(16, height * cb // 32)),
            launch_pdl=True,
            **_OPTIONS,
        )
    if len(pieces) > 1:
        grad_weight.copy_(sums)
    return grad_in, grad_weight
