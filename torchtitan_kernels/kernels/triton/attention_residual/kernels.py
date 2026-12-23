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
  ATen's [D] multiplies and casts.

The kernels (their launch shapes never change the bits):

- Forward: per row, rstd and the score, the row held in registers between
  its two sums (one read); per token and block of columns, the softmax and
  the output. From ``fused.MIN_TOKENS`` tokens on (and D a multiple of 1024),
  ``fused.py``'s Gluon kernel instead, which reads each value once.
- Backward: per row, grad_probs; per row, the softmax backward, grad_rstd
  and grad_var, written with rstd and probs as one 16-byte record per row;
  then the column sum, which visits each (row, column) once and so also
  computes and stores the values' gradient there. The row pieces of one size
  run in one launch. Last, one small kernel adds the pieces' sums and
  computes both weights' gradients.

The elementwise fp32 math runs on pairs of adjacent values, one instruction
per pair (bf16 unpacking, and Blackwell's packed fp32 multiply and add, which
round each element as the scalar instructions do).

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

from torchtitan_kernels.kernels.triton.attention_residual import fused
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


# Elementwise fp32 math on pairs: each thread holds its values in pairs of
# adjacent elements, and these take one instruction per pair. Every result is
# the IEEE round-to-nearest result of the scalar op (denormals kept), so the
# bits are those of the scalar code. The packed multiply and add (f32x2) need
# sm_100 or newer.


@triton.jit
def _unpack(x):
    # Two bf16 in one register (element 0 low) -> two fp32, exactly: one
    # instruction each (a bf16 is an fp32's high half).
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    return tl.inline_asm_elementwise(
        "{ shl.b32 $0, $2, 16; and.b32 $1, $2, 0xFFFF0000; }",
        "=&r,=&r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _unpack_again(x):
    # _unpack, written differently so that the compiler doesn't merge it
    # with an earlier _unpack of x and keep both fp32 values live instead of
    # the bf16 pair (twice the registers)
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    return tl.inline_asm_elementwise(
        "{ and.b32 $1, $2, 0xFFFF0000; shl.b32 $0, $2, 16; }",
        "=&r,=&r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _mul(a, b):
    # a * b: two multiplies per instruction
    return tl.inline_asm_elementwise(
        "{ .reg .b64 ra, rb, rd; mov.b64 ra, {$2, $3}; mov.b64 rb, {$4, $5}; "
        "mul.rn.f32x2 rd, ra, rb; mov.b64 {$0, $1}, rd; }",
        "=r,=r,r,r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _add(a, b):
    # a + b: two adds per instruction
    return tl.inline_asm_elementwise(
        "{ .reg .b64 ra, rb, rd; mov.b64 ra, {$2, $3}; mov.b64 rb, {$4, $5}; "
        "add.rn.f32x2 rd, ra, rb; mov.b64 {$0, $1}, rd; }",
        "=r,=r,r,r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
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
        x = _unpack(x)
        acc = _add(acc, _mul(x, x))
    var = _lane_total(acc, 1, W) * factor
    rstd = _rsqrt(var + eps)
    tl.store(RSTD + row, rstd)
    acc = tl.zeros([1, W, 4], tl.float32)
    rstd_b = tl.broadcast_to(rstd[:, None, None], [1, W, 4])
    for k in tl.static_range(K):
        keys = _mul(_unpack_again(xs[k]), rstd_b)
        if FUSE_SW:
            sw = _score_weight(PW, NW, k, W, D, EVEN)
        else:
            c, cmask = _chunk(k, W, D)
            if EVEN:
                sw = tl.load(SW + c)
            else:
                sw = tl.load(SW + c, mask=cmask, other=0.0)
        acc = _add(acc, _mul(keys, sw[None]))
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
    # entries, then sum_m probs[m] * v[m] into accumulator m % 4. The last
    # token first: the rows kernel read its rows last, so some are still in
    # L2.
    t = tl.num_programs(0) - 1 - tl.program_id(0).to(tl.int64)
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
        acc = _add(acc, _mul(_unpack(g), _unpack(x)))
    tl.store(GPROBS + row, _lane_total(acc, 1, W))


@triton.jit
def _grad_rstd_kernel(
    BRES,
    PART,
    SW,
    RSTD,
    PROBS,
    GPROBS,
    ROWD,
    sb_t,
    sb_m,
    sp_t,
    inv_d,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    W: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    EVEN: tl.constexpr,
):
    # One row: the softmax backward for its entry, then grad_rstd (a row sum
    # in ATen's order) and grad_var, the factor of the rstd's contribution to
    # the values' gradient; every load issued at once. It writes the row's
    # record for the column kernel.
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
    prob = _pick(probs_all, j[None, :] == m[:, None], 1)
    V: tl.constexpr = D // 4
    K: tl.constexpr = (V + W - 1) // W
    acc = tl.zeros([1, W, 4], tl.float32)
    gs = tl.broadcast_to(gscore[:, None, None], [1, W, 4])
    for k in tl.static_range(K):
        x = _load_vectors(ptr, k, W, D, EVEN)
        c, cmask = _chunk(k, W, D)
        if EVEN:
            sw = tl.load(SW + c)
        else:
            sw = tl.load(SW + c, mask=cmask, other=0.0)
        grad_keys = _mul(gs, sw[None])
        acc = _add(acc, _mul(grad_keys, _unpack(x)))
    grad_rstd = _lane_total(acc, 1, W)
    rstd = tl.load(RSTD + row)
    r3 = (rstd * rstd) * rstd
    gvar = ((grad_rstd * -0.5) * r3) * inv_d
    # The row's record for the column kernel, (rstd, grad_score, prob,
    # grad_var): one 16-byte store, after every load.
    f = tl.arange(0, 4)[None, :]
    rec = tl.where(f == 0, rstd[:, None], gscore[:, None])
    rec = tl.where(f == 2, prob[:, None], rec)
    rec = tl.where(f == 3, gvar[:, None], rec)
    tl.store(ROWD + row[:, None].to(tl.int64) * 4 + f, rec)


@triton.jit
def _grad_columns_kernel(
    BRES,
    pdelta,
    GRAD,
    SW,
    ROWD,
    GBRES,
    gdelta,
    OUTPART,
    row0,
    R,
    sb_t,
    sb_m,
    sp_t,
    stride,
    part_strides,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    CONTIG: tl.constexpr,
    ROWS32: tl.constexpr,
    ALIGN: tl.constexpr,
    STAGES: tl.constexpr,
):
    # One CTA z of ATen's column sum over R rows (from row0) of the fp32
    # product grad_scores * (v * rstd): warp y adds rows y + z * BH +
    # (4 j + i) * stride into accumulator i. It visits each (row, column)
    # once, so it computes and stores the values' gradient there too. Each
    # step loads its four row blocks before any math, so the loads of a step
    # never wait on its stores. Equal row pieces run in one launch: piece
    # program_id(2) starts at row0 + program_id(2) * R and has its own
    # partial sums. The steps whose rows are all below R run unmasked; the
    # last, partial one masked.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    if ROWS32:  # every row index fits in 32 bits (checked on the host)
        row0 += tl.program_id(2) * R
    else:
        row0 = tl.cast(row0, tl.int64) + tl.program_id(2).to(tl.int64) * R
    OUTPART += tl.program_id(2).to(tl.int64) * part_strides[0]
    EVEN: tl.constexpr = D % CB == 0
    cmask = cols < D
    if EVEN:
        sw = tl.load(SW + cols)
    else:
        sw = tl.load(SW + cols, mask=cmask, other=0.0)
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    rows_ok = start >= 0
    # the steps j whose rows start + (4 j + i) stride are all below R
    full = tl.maximum((R - 3 * stride - BH * (z + 1) + 4 * stride) // (4 * stride), 0)
    for j in tl.range(0, full, num_stages=STAGES):
        r = row0 + start + 4 * j * stride
        x0, g0, e0, d0 = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
            gdelta,
            r,
            rows_ok,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            False,
        )
        x1, g1, e1, d1 = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
            gdelta,
            r + stride,
            rows_ok,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            False,
        )
        x2, g2, e2, d2 = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
            gdelta,
            r + 2 * stride,
            rows_ok,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            False,
        )
        x3, g3, e3, d3 = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
            gdelta,
            r + 3 * stride,
            rows_ok,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            D,
            HAS_PARTIAL,
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            False,
        )
        a0 = _add(
            a0,
            _grad_and_product(
                GBRES, sw, x0, g0, e0, d0, rows_ok, cols, cmask, not EVEN, False
            ),
        )
        a1 = _add(
            a1,
            _grad_and_product(
                GBRES, sw, x1, g1, e1, d1, rows_ok, cols, cmask, not EVEN, False
            ),
        )
        a2 = _add(
            a2,
            _grad_and_product(
                GBRES, sw, x2, g2, e2, d2, rows_ok, cols, cmask, not EVEN, False
            ),
        )
        a3 = _add(
            a3,
            _grad_and_product(
                GBRES, sw, x3, g3, e3, d3, rows_ok, cols, cmask, not EVEN, False
            ),
        )
    for j in range(full, tl.cdiv(R, 4 * stride)):
        r = start + 4 * j * stride
        x, g, e, d = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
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
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            True,
        )
        a0 = _add(
            a0,
            _grad_and_product(GBRES, sw, x, g, e, d, r < R, cols, cmask, False, True),
        )
        r += stride
        x, g, e, d = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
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
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            True,
        )
        a1 = _add(
            a1,
            _grad_and_product(GBRES, sw, x, g, e, d, r < R, cols, cmask, False, True),
        )
        r += stride
        x, g, e, d = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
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
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            True,
        )
        a2 = _add(
            a2,
            _grad_and_product(GBRES, sw, x, g, e, d, r < R, cols, cmask, False, True),
        )
        r += stride
        x, g, e, d = _load_rows(
            BRES,
            pdelta,
            GRAD,
            ROWD,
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
            CONTIG,
            ROWS32,
            ALIGN,
            not EVEN,
            True,
        )
        a3 = _add(
            a3,
            _grad_and_product(GBRES, sw, x, g, e, d, r < R, cols, cmask, False, True),
        )
    store_partials(OUTPART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@triton.jit
def _load_rows(
    BRES,
    pdelta,
    GRAD,
    ROWD,
    gdelta,
    rows,
    row_mask,
    cols,
    cmask,
    M: tl.constexpr,
    N: tl.constexpr,
    sb_t,
    sb_m,
    sp_t,
    D: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
    CONTIG: tl.constexpr,
    ROWS32: tl.constexpr,
    ALIGN: tl.constexpr,
    COL_MASK: tl.constexpr,
    ROW_MASK: tl.constexpr,
):
    # The rows' values, grad rows and records (rstd, grad_score, prob,
    # grad_var: one 16-byte load per row), and the offsets of their values'
    # gradients. A partial block's row is addressed from the block
    # residual's base (pdelta, gdelta: the distances in elements from the
    # block residual and its gradient to the partial block and its gradient),
    # so each value takes one load and one store. A select hides the offsets'
    # divisibility from the compiler, which then loads one value at a time;
    # ALIGN (checked on the host) restores it. With ROWS32 (the host checked
    # that every row index is below ROWS32_LIMIT = 2^31) a row's token and
    # entry are 32-bit math, each product widened to 64 bits; without, all of
    # it is 64-bit. With CONTIG (a contiguous block residual) a block row's
    # value and gradient sit at the same offset, (t N + m) D = (row - t) D
    # with a partial block (M = N + 1), row D without.
    if ROWS32:
        t = (rows.to(tl.uint32) // M).to(tl.int32)
    else:
        t = rows.to(tl.int64) // M
    t64 = t.to(tl.int64)
    tD = t64 * D
    if HAS_PARTIAL:
        m = rows - t * M
        doffs = (rows - t).to(tl.int64) * D
        if CONTIG:
            offs = doffs
        else:
            offs = t64 * sb_t + m.to(tl.int64) * sb_m
        in_part = m == N
        offs = tl.multiple_of(tl.where(in_part, pdelta + t64 * sp_t, offs), ALIGN)
        doffs = tl.multiple_of(tl.where(in_part, gdelta + tD, doffs), ALIGN)
    else:
        doffs = rows.to(tl.int64) * D
        if CONTIG:
            offs = doffs
        else:
            m = rows - t * M
            offs = tl.multiple_of(t64 * sb_t + m.to(tl.int64) * sb_m, ALIGN)
    xp = BRES + offs[:, None] + cols[None, :]
    gp = GRAD + tD[:, None] + cols[None, :]
    rp = ROWD + rows[:, None].to(tl.int64) * 4 + tl.arange(0, 4)[None, :]
    if ROW_MASK:
        mask = row_mask[:, None] & cmask[None, :]
        rec = tl.load(rp, mask=row_mask[:, None], other=0.0)
        x = tl.load(xp, mask=mask, other=0.0)
        g = tl.load(gp, mask=mask, other=0.0)
    else:
        rec = tl.load(rp)
        if COL_MASK:
            mask = cmask[None, :] & row_mask[:, None]
            x = tl.load(xp, mask=mask, other=0.0)
            g = tl.load(gp, mask=mask, other=0.0)
        else:
            x = tl.load(xp)
            g = tl.load(gp)
    return x, g, rec, doffs


@triton.jit
def _grad_and_product(
    GBRES,
    sw,
    x,
    g,
    rec,
    doffs,
    row_mask,
    cols,
    cmask,
    COL_MASK: tl.constexpr,
    ROW_MASK: tl.constexpr,
):
    # The rows' values' gradient, stored, adding autograd's three
    # contributions in the order they arrive; returns native's
    # score-weight-gradient product grad_scores * keys, keys = v * rstd.
    rstd_prob, gscore_gvar = tl.split(tl.reshape(rec, [rec.shape[0], 2, 2]))
    rstd, prob = tl.split(rstd_prob)
    gscore, gvar = tl.split(gscore_gvar)
    shape: tl.constexpr = x.shape
    x = _unpack(x)
    rstd = tl.broadcast_to(rstd[:, None], shape)
    gscore = tl.broadcast_to(gscore[:, None], shape)
    g1 = _mul(_unpack(g), tl.broadcast_to(prob[:, None], shape))
    g2 = _mul(_mul(gscore, tl.broadcast_to(sw[None, :], shape)), rstd)
    g3 = _mul(tl.broadcast_to(gvar[:, None], shape), _add(x, x))  # x * 2, exactly
    dv = _add(_add(g1, g2), g3).to(tl.bfloat16)
    dp = GBRES + doffs[:, None] + cols[None, :]
    if ROW_MASK or COL_MASK:
        tl.store(dp, dv, mask=row_mask[:, None] & cmask[None, :])
    else:
        tl.store(dp, dv)
    return _mul(gscore, _mul(x, rstd))


@triton.jit
def _weight_grads_kernel(SUMS, PW, NW, GPW, GNW, PIECES, C, CB: tl.constexpr):
    # The score weight's gradient: the row pieces' sums added in order, as
    # ATen adds each piece's sum into the output, ((s0 + s1) + s2) + ...;
    # then the two weights' gradients, ATen's fp32 multiplies by the other
    # weight and casts to each weight's dtype, as native's autograd runs them.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    s = tl.load(SUMS + cols, mask=cmask, other=0.0)
    for k in range(1, PIECES):
        s = s + tl.load(SUMS + k * C + cols, mask=cmask, other=0.0)
    pw = tl.load(PW + cols, mask=cmask, other=0.0).to(tl.float32)
    nw = tl.load(NW + cols, mask=cmask, other=0.0).to(tl.float32)
    tl.store(GNW + cols, (s * pw).to(GNW.dtype.element_ty), mask=cmask)
    tl.store(GPW + cols, (s * nw).to(GPW.dtype.element_ty), mask=cmask)


# No compiler contraction: every multiply and add rounds on its own, as ATen's
# kernels do (the one fma above is nvcc's in the softmax backward); libdevice's
# expf without flushing denormals, as CUDA's.
_LAUNCH = {"enable_fp_fusion": False, "enable_reflect_ftz": False}


# Launch shapes; free: ATen's orders fix only what each lane or accumulator
# adds in turn. Tuned on GB300 at 4k to 256k tokens.
# Warps per row of the row kernels, at 32 lanes per row (more lanes, below 16
# rows, scale them): each holds its row's loads in registers.
ROW_WARPS = {"forward": 2, "grad_probs": 1, "grad_rstd": 2}


def _output_block(entries: int) -> tuple[int, int]:
    # (columns per program, warps) of the output kernel: 16 columns per
    # thread, 8 with more entries, whose loads would fill the registers
    if entries <= 2:
        return 1024, 2
    return (512, 1) if entries <= 6 else (256, 1)


# (columns per program, warps, pipeline stages) of the column kernel
COLUMN_BLOCK = (128, 2, 3)
# Below this many rows (T * entries) the column kernel's row index math is
# 32-bit; from it on, 64-bit.
ROWS32_LIMIT = 2**31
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
    if fused.takes(bres, part, sp_t, lanes):
        factor = mean_factor(rows, dim)
        return fused.forward(bres, part, has_partial, proj_D, norm_D, factor, eps)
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
    cols, warps = _output_block(entries)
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
    # per row: rstd, grad_score, prob, grad_var
    rowd_R4 = torch.empty(rows, 4, device=dev, dtype=torch.float32)
    _grad_rstd_kernel[(rows,)](
        bres,
        part,
        sw_D,
        rstd_R,
        probs_R,
        gprobs_R,
        rowd_R4,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        float(np.float32(1.0) / np.float32(dim)),
        D=dim,
        M=entries,
        N=num_blocks,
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
    sums = _columns(
        bres,
        part,
        sp_t,
        grad_TD,
        sw_D,
        rowd_R4,
        grad_bres,
        grad_part,
        entries,
        has_partial,
    )
    grad_proj = torch.empty(1, dim, device=dev, dtype=projection_weight_1D.dtype)
    grad_norm = torch.empty(dim, device=dev, dtype=norm_weight_D.dtype)
    _weight_grads_kernel[(triton.cdiv(dim, 1024),)](
        sums,
        _unit_stride(projection_weight_1D.reshape(dim)),
        _unit_stride(norm_weight_D),
        grad_proj,
        grad_norm,
        sums.shape[0],
        dim,
        CB=1024,
        num_warps=4,
        **_LAUNCH,
    )
    return grad_part if has_partial else None, grad_bres, grad_proj, grad_norm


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
    rowd_R4,
    grad_bres,
    grad_part,
    entries,
    has_partial,
):
    # The values' gradients (into grad_bres and grad_part) and the score
    # weight's gradient, ATen's column sum, in row pieces (row_pieces); pieces
    # of one size, which share a configuration, run in one launch. Returns
    # each piece's sum, [pieces, D] fp32.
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
    contig = bres.stride(1) == dim and bres.stride(0) == num_blocks * dim
    rows32 = rows < ROWS32_LIMIT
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
            rowd_R4,
            grad_bres,
            gdelta,
            part_sums,
            row0,
            n,
            bres.stride(0),
            bres.stride(1),
            sp_t,
            stride,
            part_sums.stride(),
            D=dim,
            M=entries,
            N=num_blocks,
            BH=height,
            CB=cols,
            HAS_PARTIAL=has_partial,
            CONTIG=contig,
            ROWS32=rows32,
            ALIGN=align,
            STAGES=stages,
            num_warps=warps,
            **_LAUNCH,
        )
        combine(part_sums, sums[k : k + count], ctas, accumulate=False)
        k += count
    return sums
