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
def _tree(s, B: tl.constexpr, N: tl.constexpr):
    # [B, N] -> [B]: a halving tree (lane i takes lane i + N / 2 first)
    if N >= 512:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 256]), axis=1), [B, 256])
    if N >= 256:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 128]), axis=1), [B, 128])
    if N >= 128:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 64]), axis=1), [B, 64])
    if N >= 64:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 32]), axis=1), [B, 32])
    if N >= 32:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 16]), axis=1), [B, 16])
    if N >= 16:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 8]), axis=1), [B, 8])
    if N >= 8:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 4]), axis=1), [B, 4])
    if N >= 4:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 2]), axis=1), [B, 2])
    if N >= 2:
        s = tl.reshape(tl.sum(tl.reshape(s, [B, 2, 1]), axis=1), [B, 1])
    return tl.reshape(s, [B])


@triton.jit
def _lane_total(acc, BR: tl.constexpr, W: tl.constexpr):
    # acc: [BR, W, 4] per-lane accumulators -> [BR]: ((a0 + a1) + a2) + a3,
    # then the halving tree over the W lanes
    u = tl.reshape(acc, [BR, W, 2, 2])
    c0, c1 = tl.split(u)
    a0, a2 = tl.split(c0)
    a1, a3 = tl.split(c1)
    return _tree(((a0 + a1) + a2) + a3, BR, W)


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
def _load_rows(
    BPTR, PPTR, in_part, mask, HAS_PARTIAL: tl.constexpr, EVICT: tl.constexpr
):
    # Each row's values from its own source: each source loads masked to its
    # rows, then a select picks the values. Through a select of the two
    # pointers instead the compiler can't see the rows' alignment, and loads
    # one value at a time.
    if HAS_PARTIAL:
        x = tl.load(BPTR, mask=mask & ~in_part, other=0.0, eviction_policy=EVICT)
        p = tl.load(PPTR, mask=mask & in_part, other=0.0, eviction_policy=EVICT)
        x = tl.where(in_part, p, x)
    else:
        x = tl.load(BPTR, mask=mask, other=0.0, eviction_policy=EVICT)
    return x


@triton.jit
def _rows_forward_kernel(
    BRES,
    PART,
    SW,
    RSTD,
    SCORE,
    R,
    M,
    N,
    sb_t,
    sb_m,
    sp_t,
    factor,
    eps,
    D: tl.constexpr,
    W: tl.constexpr,
    BR: tl.constexpr,
    UNROLL: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
):
    # Per row: rstd from the mean of squares, then the score, each a row sum
    # in ATen's order (see the module docstring).
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rmask = rows < R
    boffs, poffs, in_part = _row_offsets(rows, M, N, sb_t, sb_m, sp_t)
    bptr = BRES + boffs[:, None, None]
    pptr = PART + poffs[:, None, None]
    in_part = in_part[:, None, None]
    V: tl.constexpr = D // 4
    K: tl.constexpr = (V + W - 1) // W
    acc = tl.zeros([BR, W, 4], tl.float32)
    for k in tl.range(K, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, W, D)
        mask = rmask[:, None, None] & cmask[None]
        x = _load_rows(
            bptr + c[None], pptr + c[None], in_part, mask, HAS_PARTIAL, "evict_last"
        )
        x = x.to(tl.float32)
        acc += x * x
    var = _lane_total(acc, BR, W) * factor
    rstd = _rsqrt(var + eps)
    tl.store(RSTD + rows, rstd, mask=rmask)
    acc = tl.zeros([BR, W, 4], tl.float32)
    for k in tl.range(K, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, W, D)
        mask = rmask[:, None, None] & cmask[None]
        x = _load_rows(
            bptr + c[None], pptr + c[None], in_part, mask, HAS_PARTIAL, "evict_first"
        )
        sw = tl.load(SW + c, mask=cmask, other=0.0)
        keys = x.to(tl.float32) * rstd[:, None, None]
        acc += keys * sw[None]
    tl.store(SCORE + rows, _lane_total(acc, BR, W), mask=rmask)


@triton.jit
def _softmax(s, mask, P: tl.constexpr):
    # s: [P] scores (padded entries masked) -> ATen's warp softmax
    s = tl.where(mask, s, float("-inf"))
    e = libdevice.exp(s - tl.max(s, axis=0))
    total = tl.sum(_tree(tl.reshape(e, [1, P]), 1, P), axis=0)  # one element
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
            x = tl.load(BRES + t * sb_t + m * sb_m + cols, mask=cmask, other=0.0)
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
    R,
    M,
    N,
    sb_t,
    sb_m,
    sp_t,
    D: tl.constexpr,
    W: tl.constexpr,
    BR: tl.constexpr,
    UNROLL: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
):
    # grad_probs = sum over D of float(grad) * v, in ATen's row order
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rmask = rows < R
    boffs, poffs, in_part = _row_offsets(rows, M, N, sb_t, sb_m, sp_t)
    bptr = BRES + boffs[:, None, None]
    pptr = PART + poffs[:, None, None]
    in_part = in_part[:, None, None]
    gptr = (GRAD + (rows // M).to(tl.int64) * D)[:, None, None]
    V: tl.constexpr = D // 4
    K: tl.constexpr = (V + W - 1) // W
    acc = tl.zeros([BR, W, 4], tl.float32)
    for k in tl.range(K, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, W, D)
        mask = rmask[:, None, None] & cmask[None]
        x = _load_rows(bptr + c[None], pptr + c[None], in_part, mask, HAS_PARTIAL, "")
        g = tl.load(gptr + c[None], mask=mask, other=0.0)
        acc += g.to(tl.float32) * x.to(tl.float32)
    tl.store(GPROBS + rows, _lane_total(acc, BR, W), mask=rmask)


@triton.jit
def _grad_values_kernel(
    BRES,
    PART,
    GRAD,
    SW,
    RSTD,
    PROBS,
    GPROBS,
    GSCORE,
    GBRES,
    GPART,
    R,
    N,
    sb_t,
    sb_m,
    sp_t,
    inv_d,
    D: tl.constexpr,
    M: tl.constexpr,
    P: tl.constexpr,
    W: tl.constexpr,
    BR: tl.constexpr,
    UNROLL: tl.constexpr,
    HAS_PARTIAL: tl.constexpr,
):
    # Per row: the softmax backward for its entry, grad_rstd (a row sum in
    # ATen's order), then the values' gradient.
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rmask = rows < R
    t = (rows // M).to(tl.int64)
    m = rows % M
    boffs, poffs, in_part = _row_offsets(rows, M, N, sb_t, sb_m, sp_t)
    bptr = BRES + boffs[:, None, None]
    pptr = PART + poffs[:, None, None]
    in_part = in_part[:, None, None]
    gbase = GRAD + t * D
    # ATen's softmax backward over the token's entries
    j = tl.arange(0, P)
    tmask = rmask[:, None] & (j < M)[None, :]
    toffs = t[:, None] * M + j[None, :]
    probs_all = tl.load(PROBS + toffs, mask=tmask, other=0.0)
    tmp = tl.load(GPROBS + toffs, mask=tmask, other=0.0) * probs_all
    total = _tree(tmp, BR, P)
    # nvcc's fma(-probs, sum, tmp); a multiply negates zeros too (Triton's
    # unary minus is 0 - x)
    gscore_all = tl.fma(probs_all * -1.0, total[:, None], tmp)
    sel = j[None, :] == m[:, None]
    gscore = _pick(gscore_all, sel, 1)
    prob = _pick(probs_all, sel, 1)
    tl.store(GSCORE + rows, gscore, mask=rmask)
    rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)
    gptr = gbase[:, None, None]
    V: tl.constexpr = D // 4
    K: tl.constexpr = (V + W - 1) // W
    acc = tl.zeros([BR, W, 4], tl.float32)
    for k in tl.range(K, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, W, D)
        mask = rmask[:, None, None] & cmask[None]
        x = _load_rows(
            bptr + c[None], pptr + c[None], in_part, mask, HAS_PARTIAL, "evict_last"
        )
        sw = tl.load(SW + c, mask=cmask, other=0.0)
        grad_keys = gscore[:, None, None] * sw[None]
        acc += grad_keys * x.to(tl.float32)
    grad_rstd = _lane_total(acc, BR, W)
    r3 = (rstd * rstd) * rstd
    grad_pow = ((grad_rstd * -0.5) * r3) * inv_d
    # Like the loads, each destination stores masked to its own rows.
    dptr = (GBRES + (t * N + m) * D)[:, None, None]
    pdptr = (GPART + t * D)[:, None, None]
    for k in tl.range(K, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, W, D)
        mask = rmask[:, None, None] & cmask[None]
        x = _load_rows(
            bptr + c[None], pptr + c[None], in_part, mask, HAS_PARTIAL, "evict_first"
        )
        x = x.to(tl.float32)
        g = tl.load(gptr + c[None], mask=mask, other=0.0)
        sw = tl.load(SW + c, mask=cmask, other=0.0)
        grad_keys = gscore[:, None, None] * sw[None]
        g1 = g.to(tl.float32) * prob[:, None, None]
        g2 = grad_keys * rstd[:, None, None]
        g3 = grad_pow[:, None, None] * (x * 2.0)
        dv = (g1 + g2) + g3
        dv = dv.to(tl.bfloat16)
        if HAS_PARTIAL:
            tl.store(dptr + c[None], dv, mask=mask & ~in_part)
            tl.store(pdptr + c[None], dv, mask=mask & in_part)
        else:
            tl.store(dptr + c[None], dv, mask=mask)


@triton.jit
def _score_weight_grad_partial_kernel(
    BRES,
    PART,
    RSTD,
    GSCORE,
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
):
    # One CTA z of ATen's column sum over R rows (from row0) of the fp32
    # product grad_scores * (v * rstd): warp y adds rows y + z * BH +
    # (4 j + i) * stride into accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(R, 4 * stride)):
        r = start + 4 * j * stride
        a0 += _product(
            BRES,
            PART,
            RSTD,
            GSCORE,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            HAS_PARTIAL,
        )
        r = r + stride
        a1 += _product(
            BRES,
            PART,
            RSTD,
            GSCORE,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            HAS_PARTIAL,
        )
        r = r + stride
        a2 += _product(
            BRES,
            PART,
            RSTD,
            GSCORE,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            HAS_PARTIAL,
        )
        r = r + stride
        a3 += _product(
            BRES,
            PART,
            RSTD,
            GSCORE,
            row0 + r,
            r < R,
            cols,
            cmask,
            M,
            N,
            sb_t,
            sb_m,
            sp_t,
            HAS_PARTIAL,
        )
    store_partials(OUTPART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@triton.jit
def _product(
    BRES,
    PART,
    RSTD,
    GSCORE,
    rows,
    row_mask,
    cols,
    cmask,
    M,
    N,
    sb_t,
    sb_m,
    sp_t,
    HAS_PARTIAL: tl.constexpr,
):
    # native's score-weight-gradient product: grad_scores * keys, keys = v * rstd
    mask = row_mask[:, None] & cmask[None, :]
    boffs, poffs, in_part = _row_offsets(rows, M, N, sb_t, sb_m, sp_t)
    bptr = BRES + boffs[:, None] + cols[None, :]
    pptr = PART + poffs[:, None] + cols[None, :]
    x = _load_rows(bptr, pptr, in_part[:, None], mask, HAS_PARTIAL, "")
    x = x.to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=row_mask, other=0.0)
    gscore = tl.load(GSCORE + rows, mask=row_mask, other=0.0)
    return gscore[:, None] * (x * rstd[:, None])


# No compiler contraction: every multiply and add rounds on its own, as ATen's
# kernels do (the one fma above is nvcc's in the softmax backward).
_LAUNCH = dict(enable_fp_fusion=False)
# (columns per program, warps) of the score weight's column sum; free: ATen's
# order fixes only which rows each accumulator adds
COLUMN_SUM_BLOCK = (512, 4)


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


# (rows per program, warps, loop unroll) of each row kernel at 32 lanes per
# row (tuned at 4k, 16k and 64k tokens); free: ATen's order fixes only what
# each lane adds in turn
ROWS_BLOCK = {"forward": (16, 8, 8), "grad_probs": (8, 4, 8), "grad_values": (8, 8, 1)}


def _rows_block(lanes, kernel):
    return ROWS_BLOCK[kernel] if lanes == 32 else (1, lanes // 32, 1)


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
    # ATen's [D] multiply of the two fp32 weights, as native runs it
    sw_D = norm_weight_D.float() * projection_weight_1D.squeeze(0).float()
    dev = bres.device
    rstd_R = torch.empty(rows, device=dev, dtype=torch.float32)
    score_R = torch.empty(rows, device=dev, dtype=torch.float32)
    block, warps, unroll = _rows_block(lanes, "forward")
    _rows_forward_kernel[(triton.cdiv(rows, block),)](
        bres,
        part,
        sw_D,
        rstd_R,
        score_R,
        rows,
        entries,
        num_blocks,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        mean_factor(rows, dim),
        eps,
        D=dim,
        W=lanes,
        BR=block,
        UNROLL=unroll,
        HAS_PARTIAL=has_partial,
        num_warps=warps,
        **_LAUNCH,
    )
    probs_R = torch.empty(rows, device=dev, dtype=torch.float32)
    out_TD = torch.empty(num_tokens, dim, device=dev, dtype=bres.dtype)
    cols = 1024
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
        num_warps=4,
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
    block, warps, unroll = _rows_block(lanes, "grad_probs")
    gprobs_R = torch.empty(rows, device=dev, dtype=torch.float32)
    _grad_probs_kernel[(triton.cdiv(rows, block),)](
        bres,
        part,
        grad_TD,
        gprobs_R,
        rows,
        entries,
        num_blocks,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        D=dim,
        W=lanes,
        BR=block,
        UNROLL=unroll,
        HAS_PARTIAL=has_partial,
        num_warps=warps,
        **_LAUNCH,
    )
    gscore_R = torch.empty(rows, device=dev, dtype=torch.float32)
    grad_bres = torch.empty(num_tokens, num_blocks, dim, device=dev, dtype=bres.dtype)
    grad_part = (
        torch.empty(num_tokens, dim, device=dev, dtype=bres.dtype)
        if has_partial
        else grad_bres
    )
    inv_d = float(np.float32(1.0) / np.float32(dim))
    block, warps, unroll = _rows_block(lanes, "grad_values")
    _grad_values_kernel[(triton.cdiv(rows, block),)](
        bres,
        part,
        grad_TD,
        sw_D,
        rstd_R,
        probs_R,
        gprobs_R,
        gscore_R,
        grad_bres,
        grad_part,
        rows,
        num_blocks,
        bres.stride(0),
        bres.stride(1),
        sp_t,
        inv_d,
        D=dim,
        M=entries,
        P=triton.next_power_of_2(entries),
        W=lanes,
        BR=block,
        UNROLL=unroll,
        HAS_PARTIAL=has_partial,
        num_warps=warps,
        **_LAUNCH,
    )
    grad_sw = _score_weight_grad(
        bres, part, sp_t, rstd_R, gscore_R, entries, has_partial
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


def _score_weight_grad(bres, part, sp_t, rstd_R, gscore_R, entries, has_partial):
    num_tokens, num_blocks, dim = bres.shape
    rows = num_tokens * entries
    out = torch.empty(1, dim, device=bres.device, dtype=torch.float32)
    cols_per_program, col_warps = COLUMN_SUM_BLOCK
    for k, (row0, n) in enumerate(row_pieces(rows, dim, element_size=4)):
        height, ctas, stride = column_sum_config(n, dim, bres.device)
        part_sums = partials(1, dim, height, ctas, bres.device)
        _score_weight_grad_partial_kernel[(triton.cdiv(dim, cols_per_program), ctas)](
            bres,
            part,
            rstd_R,
            gscore_R,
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
            CB=cols_per_program,
            HAS_PARTIAL=has_partial,
            num_warps=col_warps,
            **_LAUNCH,
        )
        combine(part_sums, out, ctas, accumulate=k > 0)
    return out[0]
