# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``attention_residual`` that match its native reference
bit for bit on the validated environment below.

Native (eager) concatenates the block residual and the partial block into the
values ``v`` [T, M, D] (M entries), casts them to fp32 and runs one ATen
kernel per op, forward and backward. These kernels compute the same values
with the same roundings, in the same order, without materializing the
[T, M, D] fp32 intermediates. Each row is one (token, entry), R = T * M rows
of D:

- Row sums over D (the variance's mean, the scores, and backward the
  probabilities' and the rstd's gradients) add as ATen's reduction of a
  contiguous fp32 [R, D] does (Reduce.cuh, vectorized along the row): W lanes
  per row (512 / min(last_pow2(R), 16), so 32 from 16 rows); lane x adds the
  16-byte vectors x, x + W, ... into 4 accumulators, one per element, each
  from +0; then ((a0 + a1) + a2) + a3; then a halving tree over the W lanes.
- Forward: ``var = sum(v * v) * factor`` (MeanOps: factor = R / (R * D) in
  fp32), ``rstd = rsqrt.approx(var + eps)`` (ATen's rsqrt),
  ``keys = v * rstd``, ``score = sum(keys * sw)`` with
  ``sw = norm_weight * projection_weight`` (fp32);
  ``probs = softmax(scores)`` over the M entries as ATen's warp softmax does
  (P = next_pow2(M) lanes, the rest padded, ``exp(s - max)`` with CUDA's
  ``expf``, a halving-tree sum, IEEE division);
  ``out = bf16(sum_m probs * v)``, the sum over the entries as ATen's reduction
  over a strided dim: entry m into accumulator m % 4 (each from +0), then
  ((a0 + a1) + a2) + a3.
- Backward (autograd's order): ``g = float(grad)``;
  ``grad_probs = sum(g * v)``; ATen's softmax backward,
  ``tmp = grad_probs * probs``, ``grad_scores = tmp - probs * sum(tmp)`` (the
  same halving tree, nvcc's contraction); ``grad_keys = grad_scores * sw``;
  ``grad_rstd = sum(grad_keys * v)``;
  ``grad_var = ((-0.5 * grad_rstd) * ((rstd * rstd) * rstd)) * fl(1 / D)``;
  the values' gradient adds autograd's three contributions in the order they
  arrive, ``bf16(((g * probs) + (grad_keys * rstd)) + grad_var * (2 v))``.
- The score weight's gradient sums ``grad_scores * keys`` over the R rows in
  the order of ATen's reduction over dim 0 of a contiguous fp32 [R, D]
  (``kernels/triton/column_sum_order.py``: its configuration depends on R and
  the SM count), recomputing the product; the two weights' gradients are
  ATen's own [D] multiplies and casts.

The kernels (their launch shapes never change the bits):

- Forward: per row, rstd and the score, the row held in registers between
  its two sums (one read); per token and block of columns, the softmax and
  the output.
- Backward: per row, grad_probs; per row, the softmax backward, grad_rstd
  and grad_var; then the column sum, which visits each (row, column) once
  and so also computes and stores the values' gradient there. The row pieces
  of one size run in one launch.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The orders are ATen's (and the reduction layouts its
choices for the row count and the GPU's SM count); other torch builds or GPUs
can change them.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.row_sum_order import tree

_VEC = 4  # fp32 elements per 16-byte vector in ATen's row sums
_MAX_THREADS = 512  # ATen's reduction block for fp32
MAX_ENTRIES = 32  # ATen's warp softmax: one element per lane up to 32


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_lanes(num_rows: int, dim: int) -> int:
    """Lanes per row of ATen's sum over dim of a contiguous fp32
    ``[num_rows, dim]`` (Reduce.cuh's setReduceConfig, vectorized input)."""
    vectors = dim // _VEC
    d0 = _last_pow2(vectors) if vectors < _MAX_THREADS else _MAX_THREADS
    d1 = _last_pow2(num_rows) if num_rows < _MAX_THREADS else _MAX_THREADS
    width = min(d0, 32)
    height = min(d1, _MAX_THREADS // width)
    width = min(d0, _MAX_THREADS // height)
    # Past this many values per lane, ATen splits a row across warps.
    if -(-dim // width) >= min(height * 16, 256):
        raise ValueError(f"triton attention_residual doesn't take D = {dim}")
    return width


def mean_factor(num_rows: int, dim: int) -> float:
    """ATen's MeanOps factor, fp32 ``num_outputs / numel``."""
    return float(np.float32(num_rows) / np.float32(num_rows * dim))


@triton.jit
def _rsqrt(v):
    # ATen's rsqrt (rsqrtf): rsqrt.approx.f32, denormals kept
    return tl.inline_asm_elementwise(
        "rsqrt.approx.f32 $0, $1;", "=r,r", [v], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _lane_total(acc, BR: tl.constexpr, W: tl.constexpr):
    # acc: [BR, W, 4] per-lane accumulators -> [BR]: ((a0 + a1) + a2) + a3,
    # then the halving tree over the W lanes
    u = tl.reshape(acc, [BR, W, 2, 2])
    c0, c1 = tl.split(u)
    a0, a2 = tl.split(c0)
    a1, a3 = tl.split(c1)
    return tree(((a0 + a1) + a2) + a3, BR, W)


@triton.jit
def _chunk(k, W: tl.constexpr, D: tl.constexpr):
    # the columns of each lane's k-th vector, [W, 4], and their mask
    c = (k * W + tl.arange(0, W)[:, None]) * 4 + tl.arange(0, 4)[None, :]
    return c, c < D


@triton.jit
def _row_offsets(rows, M, N, sb_t, sb_m, sp_t):
    # Offsets of each row's first value in the block residual (entry m < N)
    # and in the partial block, and whether the row is the partial block's
    # (m == N)
    t = (rows // M).to(tl.int64)
    m = (rows % M).to(tl.int64)
    return t * sb_t + m * sb_m, t * sp_t, m == N


@triton.jit
def _row_pointer(BRES, PART, M, N, sb_t, sb_m, sp_t, HAS_PARTIAL: tl.constexpr):
    # This program's row (one per program): its first value, in the block
    # residual or the partial block. Scalars, so the compiler sees the
    # strides' divisibility and loads 16-byte vectors.
    boffs, poffs, in_part = _row_offsets(tl.program_id(0), M, N, sb_t, sb_m, sp_t)
    if HAS_PARTIAL:
        return tl.where(in_part, PART + poffs, BRES + boffs)
    return BRES + boffs


@triton.jit
def _load_vectors(ptr, k, W: tl.constexpr, D: tl.constexpr, EVEN: tl.constexpr):
    # Each lane's k-th vector of the row at ptr, [1, W, 4]
    c, cmask = _chunk(k, W, D)
    if EVEN:
        return tl.load(ptr + c[None])
    return tl.load(ptr + c[None], mask=cmask[None], other=0.0)


@triton.jit
def _bf16_bits_to_f32(x):
    # bf16 -> fp32 exactly, by its bits (a bf16 is an fp32's high half).
    # Written apart from .to() so that the compiler keeps the bf16 values in
    # registers, not both conversions' fp32 results.
    return (x.to(tl.int16, bitcast=True).to(tl.int32) << 16).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _rows_forward_kernel(
    BRES,
    PART,
    PW,
    NW,
    SW,
    RSTD,
    SCORE,
    M,
    N,
    sb_t,
    sb_m,
    sp_t,
    factor,
    eps,
    D: tl.constexpr,
    W: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    EVEN: tl.constexpr,
    FUSE_SW: tl.constexpr,
):
    # One row: rstd from the mean of squares, then the score, each a row sum
    # in ATen's order (see the module docstring). The row stays in registers
    # between the two sums: it is read once, every load issued at once. With
    # FUSE_SW (few rows, where a launch costs more than the multiplies) each
    # row computes the score weight from the two weights, and the first
    # program stores it for the backward; else SW holds it.
    row = tl.program_id(0) + tl.arange(0, 1)
    ptr = _row_pointer(BRES, PART, M, N, sb_t, sb_m, sp_t, HAS_PARTIAL)
    V: tl.constexpr = D // 4
    K: tl.constexpr = (V + W - 1) // W
    xs = ()
    acc = tl.zeros([1, W, 4], tl.float32)
    for k in tl.static_range(K):
        x = _load_vectors(ptr, k, W, D, EVEN)
        xs = xs + (x,)
        x = x.to(tl.float32)
        acc += x * x
    var = _lane_total(acc, 1, W) * factor
    rstd = _rsqrt(var + eps)
    tl.store(RSTD + row, rstd)
    acc = tl.zeros([1, W, 4], tl.float32)
    for k in tl.static_range(K):
        keys = _bf16_bits_to_f32(xs[k]) * rstd[:, None, None]
        if FUSE_SW:
            sw = _score_weight(PW, NW, k, W, D, EVEN)
        else:
            c, cmask = _chunk(k, W, D)
            if EVEN:
                sw = tl.load(SW + c)
            else:
                sw = tl.load(SW + c, mask=cmask, other=0.0)
        acc += keys * sw[None]
    tl.store(SCORE + row, _lane_total(acc, 1, W))
    # after every load: a load after a store the compiler can't prove apart
    # from it would wait for the store
    if FUSE_SW and tl.program_id(0) == 0:
        for k in tl.static_range(K):
            c, cmask = _chunk(k, W, D)
            tl.store(SW + c, _score_weight(PW, NW, k, W, D, EVEN), mask=cmask)


@triton.jit
def _score_weight_kernel(PW, NW, SW, D, BLOCK: tl.constexpr):
    # the score weight: ATen's multiply of the two fp32 weights, as native
    # runs it
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cmask = c < D
    nw = tl.load(NW + c, mask=cmask, other=0.0).to(tl.float32)
    sw = nw * tl.load(PW + c, mask=cmask, other=0.0).to(tl.float32)
    tl.store(SW + c, sw, mask=cmask)


@triton.jit
def _score_weight(PW, NW, k, W: tl.constexpr, D: tl.constexpr, EVEN: tl.constexpr):
    # the score weight at each lane's k-th vector, [W, 4]: ATen's multiply of
    # the two fp32 weights, as native runs it
    c, cmask = _chunk(k, W, D)
    if EVEN:
        return tl.load(NW + c).to(tl.float32) * tl.load(PW + c).to(tl.float32)
    nw = tl.load(NW + c, mask=cmask, other=0.0).to(tl.float32)
    return nw * tl.load(PW + c, mask=cmask, other=0.0).to(tl.float32)


@triton.jit
def _softmax(s, mask, P: tl.constexpr):
    # s: [P] scores (padded entries masked) -> ATen's warp softmax
    s = tl.where(mask, s, float("-inf"))
    e = libdevice.exp(s - tl.max(s, axis=0))
    total = tl.sum(tree(tl.reshape(e, [1, P]), 1, P), axis=0)  # one element
    return tl.math.div_rn(e, tl.zeros([P], tl.float32) + total)


@triton.jit
def _pick(x, sel, axis: tl.constexpr):
    # the selected element along axis, exactly: x + -0 is x for every x,
    # signed zeros included
    return tl.sum(tl.where(sel, x, -0.0), axis=axis)


@triton.jit
def _output_kernel(
    BRES,
    PART,
    SCORE,
    PROBS,
    OUT,
    N,
    sb_t,
    sb_m,
    sp_t,
    D: tl.constexpr,
    M: tl.constexpr,
    P: tl.constexpr,
    DB: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
):
    # Token t, columns [DB * pid1, DB * (pid1 + 1)): the softmax over the
    # entries, then sum_m probs[m] * v[m] into accumulator m % 4.
    t = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, P)
    jmask = j < M
    probs = _softmax(tl.load(SCORE + t * M + j, mask=jmask, other=0.0), jmask, P)
    if tl.program_id(1) == 0:
        tl.store(PROBS + t * M + j, probs, mask=jmask)
    cols = tl.program_id(1) * DB + tl.arange(0, DB)
    cmask = cols < D
    a0 = tl.zeros([DB], tl.float32)
    a1 = tl.zeros([DB], tl.float32)
    a2 = tl.zeros([DB], tl.float32)
    a3 = tl.zeros([DB], tl.float32)
    for m in tl.static_range(M):
        if HAS_PARTIAL and m == M - 1:
            x = tl.load(PART + t * sp_t + cols, mask=cmask, other=0.0)
        else:
            # 64-bit offsets: m * sb_m alone could overflow 32 bits
            offs = t * sb_t + tl.full([], m, tl.int64) * sb_m
            x = tl.load(BRES + offs + cols, mask=cmask, other=0.0)
        y = _pick(probs, j == m, 0) * x.to(tl.float32)
        if m % 4 == 0:
            a0 += y
        elif m % 4 == 1:
            a1 += y
        elif m % 4 == 2:
            a2 += y
        else:
            a3 += y
    out = ((a0 + a1) + a2) + a3
    tl.store(OUT + t * D + cols, out.to(OUT.dtype.element_ty), mask=cmask)


@triton.jit
def _grad_probs_kernel(
    BRES,
    PART,
    GRAD,
    GPROBS,
    M,
    N,
    sb_t,
    sb_m,
    sp_t,
    D: tl.constexpr,
    W: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    EVEN: tl.constexpr,
):
    # One row: grad_probs = sum over D of float(grad) * v, in ATen's row
    # order; every load issued at once
    row = tl.program_id(0) + tl.arange(0, 1)
    ptr = _row_pointer(BRES, PART, M, N, sb_t, sb_m, sp_t, HAS_PARTIAL)
    gptr = GRAD + (tl.program_id(0) // M).to(tl.int64) * D
    V: tl.constexpr = D // 4
    K: tl.constexpr = (V + W - 1) // W
    acc = tl.zeros([1, W, 4], tl.float32)
    for k in tl.static_range(K):
        x = _load_vectors(ptr, k, W, D, EVEN)
        g = _load_vectors(gptr, k, W, D, EVEN)
        acc += g.to(tl.float32) * x.to(tl.float32)
    tl.store(GPROBS + row, _lane_total(acc, 1, W))


@triton.jit
def _grad_rstd_kernel(
    BRES,
    PART,
    SW,
    RSTD,
    PROBS,
    GPROBS,
    GSCORE,
    GVAR,
    N,
    sb_t,
    sb_m,
    sp_t,
    inv_d,
    D: tl.constexpr,
    M: tl.constexpr,
    P: tl.constexpr,
    W: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    EVEN: tl.constexpr,
):
    # One row: the softmax backward for its entry, then grad_rstd (a row sum
    # in ATen's order) and grad_var, the factor of the rstd's contribution to
    # the values' gradient; every load issued at once.
    row = tl.program_id(0) + tl.arange(0, 1)
    t = (row // M).to(tl.int64)
    m = row % M
    ptr = _row_pointer(BRES, PART, M, N, sb_t, sb_m, sp_t, HAS_PARTIAL)
    # ATen's softmax backward over the token's entries
    j = tl.arange(0, P)
    tmask = (j < M)[None, :]
    toffs = t[:, None] * M + j[None, :]
    probs_all = tl.load(PROBS + toffs, mask=tmask, other=0.0)
    tmp = tl.load(GPROBS + toffs, mask=tmask, other=0.0) * probs_all
    total = tree(tmp, 1, P)
    # nvcc's fma(-probs, sum, tmp); a multiply negates zeros too (Triton's
    # unary minus is 0 - x)
    gscore_all = tl.fma(probs_all * -1.0, total[:, None], tmp)
    gscore = _pick(gscore_all, j[None, :] == m[:, None], 1)
    tl.store(GSCORE + row, gscore)
    V: tl.constexpr = D // 4
    K: tl.constexpr = (V + W - 1) // W
    acc = tl.zeros([1, W, 4], tl.float32)
    for k in tl.static_range(K):
        x = _load_vectors(ptr, k, W, D, EVEN)
        c, cmask = _chunk(k, W, D)
        if EVEN:
            sw = tl.load(SW + c)
        else:
            sw = tl.load(SW + c, mask=cmask, other=0.0)
        grad_keys = gscore[:, None, None] * sw[None]
        acc += grad_keys * x.to(tl.float32)
    grad_rstd = _lane_total(acc, 1, W)
    rstd = tl.load(RSTD + row)
    r3 = (rstd * rstd) * rstd
    tl.store(GVAR + row, ((grad_rstd * -0.5) * r3) * inv_d)


@triton.jit
def _grad_columns_kernel(
    BRES,
    pdelta,
    GRAD,
    SW,
    RSTD,
    PROBS,
    GSCORE,
    GVAR,
    GBRES,
    gdelta,
    OUTPART,
    row0,
    R,
    M,
    N,
    sb_t,
    sb_m,
    sp_t,
    stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    ALIGN: tl.constexpr,
    STAGES: tl.constexpr,
):
    # One CTA z of ATen's column sum over R rows (from row0) of the fp32
    # product grad_scores * (v * rstd): warp y adds rows y + z * BH +
    # (4 j + i) * stride into accumulator i. It visits each (row, column)
    # once, so it computes and stores the values' gradient there too.
    # Equal row pieces run in one launch: piece program_id(2) starts at row0
    # + program_id(2) * R and has its own partial sums.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    row0 += tl.program_id(2) * R
    OUTPART += tl.program_id(2).to(tl.int64) * part_strides[0]
    cmask = cols < D
    sw = tl.load(SW + cols, mask=cmask, other=0.0)
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in tl.range(0, tl.cdiv(R, 4 * stride), num_stages=STAGES):
        r = start + 4 * j * stride
        a0 += _product_and_grad(
            BRES,
            pdelta,
            GRAD,
            sw,
            RSTD,
            PROBS,
            GSCORE,
            GVAR,
            GBRES,
            gdelta,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            ALIGN,
        )
        r = r + stride
        a1 += _product_and_grad(
            BRES,
            pdelta,
            GRAD,
            sw,
            RSTD,
            PROBS,
            GSCORE,
            GVAR,
            GBRES,
            gdelta,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            ALIGN,
        )
        r = r + stride
        a2 += _product_and_grad(
            BRES,
            pdelta,
            GRAD,
            sw,
            RSTD,
            PROBS,
            GSCORE,
            GVAR,
            GBRES,
            gdelta,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            ALIGN,
        )
        r = r + stride
        a3 += _product_and_grad(
            BRES,
            pdelta,
            GRAD,
            sw,
            RSTD,
            PROBS,
            GSCORE,
            GVAR,
            GBRES,
            gdelta,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            ALIGN,
        )
    store_partials(OUTPART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@triton.jit
def _product_and_grad(
    BRES,
    pdelta,
    GRAD,
    sw,
    RSTD,
    PROBS,
    GSCORE,
    GVAR,
    GBRES,
    gdelta,
    rows,
    row_mask,
    cols,
    cmask,
    M,
    N,
    sb_t,
    sb_m,
    sp_t,
    D: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    ALIGN: tl.constexpr,
):
    # The rows' values' gradient, stored, adding autograd's three
    # contributions in the order they arrive; returns native's
    # score-weight-gradient product grad_scores * keys, keys = v * rstd.
    mask = row_mask[:, None] & cmask[None, :]
    t = (rows // M).to(tl.int64)
    m = rows % M
    # One load and one store per value: a partial block's row is addressed
    # from the block residual's base (pdelta, gdelta: the distances in
    # elements from the block residual and its gradient to the partial block
    # and its gradient). A select hides the offsets' divisibility from the
    # compiler, which then loads one value at a time; ALIGN (checked on the
    # host) restores it.
    offs = t * sb_t + m.to(tl.int64) * sb_m  # m * sb_m can pass 32 bits
    doffs = (t * N + m) * D
    if HAS_PARTIAL:
        in_part = m == N
        offs = tl.multiple_of(tl.where(in_part, pdelta + t * sp_t, offs), ALIGN)
        doffs = tl.multiple_of(tl.where(in_part, gdelta + t * D, doffs), ALIGN)
    x = tl.load(BRES + offs[:, None] + cols[None, :], mask=mask, other=0.0)
    x = x.to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=row_mask, other=0.0)
    gscore = tl.load(GSCORE + rows, mask=row_mask, other=0.0)
    prob = tl.load(PROBS + rows, mask=row_mask, other=0.0)
    gvar = tl.load(GVAR + rows, mask=row_mask, other=0.0)
    g = tl.load(GRAD + t[:, None] * D + cols[None, :], mask=mask, other=0.0)
    g1 = g.to(tl.float32) * prob[:, None]
    g2 = (gscore[:, None] * sw[None, :]) * rstd[:, None]
    g3 = gvar[:, None] * (x * 2.0)
    dv = ((g1 + g2) + g3).to(tl.bfloat16)
    tl.store(GBRES + doffs[:, None] + cols[None, :], dv, mask=mask)
    return gscore[:, None] * (x * rstd[:, None])


@triton.jit
def _sum_pieces_kernel(SUMS, OUT, PIECES, C, CB: tl.constexpr):
    # The row pieces' sums added in order, as ATen adds each piece's sum into
    # the output: ((s0 + s1) + s2) + ...
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    s = tl.load(SUMS + cols, mask=cmask, other=0.0)
    for k in range(1, PIECES):
        s = s + tl.load(SUMS + k * C + cols, mask=cmask, other=0.0)
    tl.store(OUT + cols, s, mask=cmask)


# No compiler contraction: every multiply and add rounds on its own, as ATen's
# kernels do (the one fma above is nvcc's in the softmax backward).
_LAUNCH = dict(enable_fp_fusion=False)


# Launch shapes; free: ATen's orders fix only what each lane or accumulator
# adds in turn. Tuned on GB300 at 4k to 256k tokens.
# Warps per row of the row kernels, at 32 lanes per row (more lanes, below 16
# rows, scale them): each holds its row's loads in registers.
ROW_WARPS = {"forward": 2, "grad_probs": 1, "grad_rstd": 2}
# (columns per program, warps) of the output kernel
OUTPUT_BLOCK = (256, 1)
# (columns per program, warps, pipeline stages) of the column kernel
COLUMN_BLOCK = (128, 2, 3)
# Up to this many rows the forward's rows kernel computes the score weight
# itself, saving a launch; past it, a kernel computes it once.
FUSE_SW_ROWS = 4096


def covers(
    partial_block_TD, block_residual_TND, projection_weight_1D, norm_weight_D
) -> bool:
    """Whether these kernels take the inputs: bf16 values (a block residual
    [T, N, D] with T >= 1 and, if given, a partial block [T, D]) with 1 to
    MAX_ENTRIES entries in all, each with its last dim contiguous, D a
    multiple of 4 small enough that ATen keeps a row in one warp, and bf16 or
    fp32 weights [1, D] and [D]. Without a partial block, native reduces the
    block residual in its own layout, so it must be contiguous (native's bits
    for other layouts aren't checked); with one, native's concatenation is
    contiguous whatever the inputs' layouts."""
    if block_residual_TND.dtype != torch.bfloat16 or block_residual_TND.dim() != 3:
        return False
    num_tokens, num_entries, dim = block_residual_TND.shape
    if partial_block_TD is None:
        if not block_residual_TND.is_contiguous():
            return False
    elif (
        partial_block_TD.dtype != torch.bfloat16
        or partial_block_TD.shape != (num_tokens, dim)
        or partial_block_TD.stride(-1) != 1
        or block_residual_TND.stride(-1) != 1
    ):
        return False
    total = num_entries + (partial_block_TD is not None)
    if not (1 <= total <= MAX_ENTRIES and num_tokens >= 1 and dim % _VEC == 0):
        return False
    if any(
        w.dtype not in (torch.bfloat16, torch.float32)
        for w in (projection_weight_1D, norm_weight_D)
    ):
        return False
    if projection_weight_1D.shape != (1, dim) or norm_weight_D.shape != (dim,):
        return False
    try:
        row_lanes(num_tokens * total, dim)
    except ValueError:  # ATen would split a row across warps
        return False
    return True


def _values(partial_block_TD, block_residual_TND):
    # (block residual, partial or a stand-in, strides), the last dim contiguous
    if block_residual_TND.stride(-1) != 1:
        block_residual_TND = block_residual_TND.contiguous()
    if partial_block_TD is None:
        return block_residual_TND, block_residual_TND, 0
    if partial_block_TD.stride(-1) != 1:
        partial_block_TD = partial_block_TD.contiguous()
    return block_residual_TND, partial_block_TD, partial_block_TD.stride(0)


def _row_warps(lanes, kernel):
    return ROW_WARPS[kernel] * lanes // 32


def _unit_stride(x):
    return x if x.stride(0) == 1 else x.contiguous()


def forward(
    partial_block_TD, block_residual_TND, projection_weight_1D, norm_weight_D, *, eps
):
    """``out_TD``, then ``rstd_R``, ``probs_R`` and the score weight ``sw_D``
    (fp32) for the backward."""
    bres, part, sp_t = _values(partial_block_TD, block_residual_TND)
    has_partial = partial_block_TD is not None
    num_tokens, num_blocks, dim = bres.shape
    entries = num_blocks + has_partial
    rows = num_tokens * entries
    lanes = row_lanes(rows, dim)
    dev = bres.device
    # the score weight, ATen's [D] multiply of the two fp32 weights as native
    # runs it
    proj_D = _unit_stride(projection_weight_1D.reshape(dim))
    norm_D = _unit_stride(norm_weight_D)
    sw_D = torch.empty(dim, device=dev, dtype=torch.float32)
    fuse_sw = rows <= FUSE_SW_ROWS
    if not fuse_sw:
        _score_weight_kernel[(triton.cdiv(dim, 1024),)](
            proj_D, norm_D, sw_D, dim, BLOCK=1024, num_warps=4, **_LAUNCH
        )
    rstd_R = torch.empty(rows, device=dev, dtype=torch.float32)
    score_R = torch.empty(rows, device=dev, dtype=torch.float32)
    _rows_forward_kernel[(rows,)](
        bres,
        part,
        proj_D,
        norm_D,
        sw_D,
        rstd_R,
        score_R,
        entries,
        num_blocks,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        mean_factor(rows, dim),
        eps,
        D=dim,
        W=lanes,
        HAS_PARTIAL=has_partial,
        EVEN=dim % (4 * lanes) == 0,
        FUSE_SW=fuse_sw,
        num_warps=_row_warps(lanes, "forward"),
        **_LAUNCH,
    )
    probs_R = torch.empty(rows, device=dev, dtype=torch.float32)
    out_TD = torch.empty(num_tokens, dim, device=dev, dtype=bres.dtype)
    cols, warps = OUTPUT_BLOCK
    _output_kernel[(num_tokens, triton.cdiv(dim, cols))](
        bres,
        part,
        score_R,
        probs_R,
        out_TD,
        num_blocks,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        D=dim,
        M=entries,
        P=triton.next_power_of_2(entries),
        DB=cols,
        HAS_PARTIAL=has_partial,
        num_warps=warps,
        **_LAUNCH,
    )
    return out_TD, rstd_R, probs_R, sw_D


def backward(
    grad_TD,
    partial_block_TD,
    block_residual_TND,
    projection_weight_1D,
    norm_weight_D,
    rstd_R,
    probs_R,
    sw_D,
):
    """The partial block's (or None), the block residual's, the projection
    weight's and the norm weight's gradients."""
    bres, part, sp_t = _values(partial_block_TD, block_residual_TND)
    has_partial = partial_block_TD is not None
    num_tokens, num_blocks, dim = bres.shape
    entries = num_blocks + has_partial
    rows = num_tokens * entries
    lanes = row_lanes(rows, dim)
    grad_TD = grad_TD.contiguous()
    dev = bres.device
    even = dim % (4 * lanes) == 0
    gprobs_R = torch.empty(rows, device=dev, dtype=torch.float32)
    _grad_probs_kernel[(rows,)](
        bres,
        part,
        grad_TD,
        gprobs_R,
        entries,
        num_blocks,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        D=dim,
        W=lanes,
        HAS_PARTIAL=has_partial,
        EVEN=even,
        num_warps=_row_warps(lanes, "grad_probs"),
        **_LAUNCH,
    )
    gscore_R = torch.empty(rows, device=dev, dtype=torch.float32)
    gvar_R = torch.empty(rows, device=dev, dtype=torch.float32)
    _grad_rstd_kernel[(rows,)](
        bres,
        part,
        sw_D,
        rstd_R,
        probs_R,
        gprobs_R,
        gscore_R,
        gvar_R,
        num_blocks,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        float(np.float32(1.0) / np.float32(dim)),
        D=dim,
        M=entries,
        P=triton.next_power_of_2(entries),
        W=lanes,
        HAS_PARTIAL=has_partial,
        EVEN=even,
        num_warps=_row_warps(lanes, "grad_rstd"),
        **_LAUNCH,
    )
    grad_bres = torch.empty(num_tokens, num_blocks, dim, device=dev, dtype=bres.dtype)
    grad_part = (
        torch.empty(num_tokens, dim, device=dev, dtype=bres.dtype)
        if has_partial
        else grad_bres
    )
    grad_sw = _columns(
        bres,
        part,
        sp_t,
        grad_TD,
        sw_D,
        rstd_R,
        probs_R,
        gscore_R,
        gvar_R,
        grad_bres,
        grad_part,
        entries,
        has_partial,
    )
    # ATen's [D] multiplies and casts, as native's autograd runs them
    grad_norm = (grad_sw * projection_weight_1D.squeeze(0).float()).to(
        norm_weight_D.dtype
    )
    grad_proj = (grad_sw * norm_weight_D.float()).to(projection_weight_1D.dtype)
    return (
        grad_part if has_partial else None,
        grad_bres,
        grad_proj.unsqueeze(0),
        grad_norm,
    )


def _distance(base: torch.Tensor, other: torch.Tensor) -> int:
    # elements from base's first to other's (both of base's dtype)
    nbytes = other.data_ptr() - base.data_ptr()
    assert nbytes % base.element_size() == 0
    return nbytes // base.element_size()


def _columns(
    bres,
    part,
    sp_t,
    grad_TD,
    sw_D,
    rstd_R,
    probs_R,
    gscore_R,
    gvar_R,
    grad_bres,
    grad_part,
    entries,
    has_partial,
):
    # The values' gradients (into grad_bres and grad_part) and the score
    # weight's gradient, ATen's column sum, in row pieces (row_pieces); pieces
    # of one size, which share a configuration, run in one launch.
    num_tokens, num_blocks, dim = bres.shape
    rows = num_tokens * entries
    cols, warps, stages = COLUMN_BLOCK
    pieces = row_pieces(rows, dim, element_size=4)
    groups = []  # [first row, rows per piece, pieces]
    for row0, n in pieces:
        if groups and groups[-1][1] == n and groups[-1][0] + groups[-1][2] * n == row0:
            groups[-1][2] += 1
        else:
            groups.append([row0, n, 1])
    pdelta = _distance(bres, part)
    gdelta = _distance(grad_bres, grad_part)
    offsets = (bres.stride(0), bres.stride(1), sp_t, dim, pdelta, gdelta)
    align = 8 if all(o % 8 == 0 for o in offsets) else 1
    sums = torch.empty(len(pieces), dim, device=bres.device, dtype=torch.float32)
    k = 0
    for row0, n, count in groups:
        height, ctas, stride = column_sum_config(n, dim, bres.device)
        part_sums = partials(count, dim, height, ctas, bres.device)
        _grad_columns_kernel[(triton.cdiv(dim, cols), ctas, count)](
            bres,
            pdelta,
            grad_TD,
            sw_D,
            rstd_R,
            probs_R,
            gscore_R,
            gvar_R,
            grad_bres,
            gdelta,
            part_sums,
            row0,
            n,
            entries,
            num_blocks,
            bres.stride(0),
            bres.stride(1),
            sp_t,
            stride,
            part_sums.stride(),
            D=dim,
            BH=height,
            CB=cols,
            HAS_PARTIAL=has_partial,
            ALIGN=align,
            STAGES=stages,
            num_warps=warps,
            **_LAUNCH,
        )
        combine(part_sums, sums[k : k + count], ctas, accumulate=False)
        k += count
    if len(pieces) == 1:
        return sums[0]
    out = torch.empty(dim, device=bres.device, dtype=torch.float32)
    _sum_pieces_kernel[(triton.cdiv(dim, 1024),)](
        sums, out, len(pieces), dim, CB=1024, num_warps=4, **_LAUNCH
    )
    return out
