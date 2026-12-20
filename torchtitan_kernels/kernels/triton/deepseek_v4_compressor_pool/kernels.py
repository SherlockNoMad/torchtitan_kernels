# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``deepseek_v4_compressor_pool`` that match its native
reference bit for bit on the validated environment below (see README.md).

Shape suffixes: L tokens, C the kv/score width (2D with overlap, else D),
G group slots, R tokens per group, J candidates per slot (2R with overlap,
else R), D head_dim, F rope pairs, P weight-gradient programs.

Native, per slot and channel, as these kernels reproduce it:

- Softmax over the J candidates (ATen's spatial softmax, one thread per
  channel): ``m`` the max from ``lowest``, ``s`` the sum of ``expf(x - m)``
  in candidate order from +0, ``p = expf(x - m) / s``.
- ``y = sum_j kv_j * p_j`` (each product rounded) in the order of ATen's sum
  over dim 1 of ``[G, J, D]``: 4 accumulators per thread over rows ``i + 4k``
  for J = 8; for J = 128 the 4 warps split the rows, warp ``w``'s
  accumulator ``i`` takes rows ``w + 4 i + 16 k``; then ``((a0 + a1) + a2) +
  a3`` and, over warps, ``(w0 + w2) + (w1 + w3)``.
- torch's fused RMSNorm on the bf16 ``y`` (``rmsnorm_order``), then the
  complex RoPE multiply ``(fma(a, c, -(b * d)), fma(b, c, a * d))``.
- Backward: the RoPE multiply by the conjugate, the fused RMSNorm's input
  and weight gradients (``rmsnorm_order``, from the forward's rstd; with
  R = 128 the forward's softmax max and sum too), then ``g_kv = dy * p``,
  ``t = (dy * kv) * p``, ``S`` the sum of ``t`` in candidate order,
  ``g_x = fma(-p, S, t)`` (ATen's spatial softmax backward); ``ape``'s
  gradient is ATen's sum over dim 0 of the gathered score gradient
  (``column_sum_order``), and ``kv``'s and ``score``'s are index_put's
  accumulation from +0, in slot order, of the gathered gradients.
"""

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
    warp_tree,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    reduce_rows_kernel,
    reduce_rows_layout,
    row_sum,
    rsqrt_approx_ftz,
    weight_grad_programs,
)

# No compiler contraction (every fma below is native's) and fp32 denormals
# kept.
_LAUNCH = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

# Launch shapes (none changes the arithmetic order), tuned at 16k tokens on
# GB300 with the L2 flushed: (channels per program, warps) of the pooling
# backward with overlap; (channels per program, warps, 16-row chunks per
# loop step) of the R = 128 pooling, forward and backward; (channels per
# program, slots per step, pipeline stages, warps) of the fixup, which
# walks one dependent chain per element: long chains of few elements with
# overlap (R = 4), short chains of many without (R = 128).
_OVERLAP_BACKWARD = (128, 2)
_CHUNKED = (64, 2, 2)
_FIXUP = {True: (32, 32, 4, 1), False: (128, 8, 1, 4)}


# -- candidates and softmax -------------------------------------------------


@triton.jit
def _slot(START, FIRST, h, G):
    # Slot h's first token, the previous slot's, the next slot's (0 if none),
    # and whether the previous slot's rows are candidates (overlap).
    s_cur = tl.load(START + h).to(tl.int64)
    has_prev = h > 0
    s_prev = tl.load(START + h - 1, mask=has_prev, other=0).to(tl.int64)
    s_next = tl.load(START + h + 1, mask=h + 1 < G, other=0).to(tl.int64)
    first = tl.load(FIRST + h).to(tl.int32)
    return s_cur, s_prev, s_next, has_prev & (first == 0)


@triton.jit
def _overlap_rows(
    KV, SCORE, APE, s_prev, s_cur, valid_prev, d, C, D: tl.constexpr, R: tl.constexpr
):
    # The 2R candidates at channels d: the previous slot's rows at channels d
    # (kv 0 and score -inf if it has none), then this slot's at D + d.
    xs = ()
    kvs = ()
    for j in tl.static_range(2 * R):
        if j < R:
            offs = (s_prev + j) * C + d
            ape = tl.load(APE + j * C + d)
            m = (d < D) & valid_prev
        else:
            offs = (s_cur + (j - R)) * C + D + d
            ape = tl.load(APE + (j - R) * C + D + d)
            m = d < D
        score = tl.load(SCORE + offs, mask=m, other=0.0)
        xs += (tl.where(m, score + ape, float("-inf")),)
        kvs += (tl.load(KV + offs, mask=m, other=0.0),)
    return xs, kvs


@triton.jit
def _softmax(xs, J: tl.constexpr):
    # ATen's spatial softmax over the J rows: the max from lowest, the sum of
    # expf(x - m) in order from +0, expf(x - m) / s.
    m = tl.full(xs[0].shape, -3.4028234663852886e38, tl.float32)
    for j in tl.static_range(J):
        m = tl.where(m < xs[j], xs[j], m)
    s = tl.zeros(xs[0].shape, tl.float32)
    for j in tl.static_range(J):
        s = s + libdevice.exp(xs[j] - m)
    ps = ()
    for j in tl.static_range(J):
        ps += (tl.math.div_rn(libdevice.exp(xs[j] - m), s),)
    return ps


@triton.jit
def _chunk_offsets(s_cur, k, d, C, CH: tl.constexpr):
    # [DB, CH] offsets of candidate rows k * CH + [0, CH) (no overlap) at
    # channels d, and of their ape rows. The rows run along the minor dim: the
    # channels are the contiguous ones, so each thread holds whole rows of CH
    # candidates for its channels and _unstack16 splits them in registers.
    j = k * CH + tl.arange(0, CH)
    return (s_cur + j)[None, :] * C + d[:, None], j[None, :] * C + d[:, None]


@triton.jit
def _unstack16(x):
    # [DB, 16] -> its 16 columns in order.
    u = tl.reshape(x, [x.shape[0], 2, 2, 2, 2])
    e0, e1 = tl.split(u)
    e0c0, e0c1 = tl.split(e0)
    e1c0, e1c1 = tl.split(e1)
    q0, q4 = tl.split(e0c0)
    q2, q6 = tl.split(e0c1)
    q1, q5 = tl.split(e1c0)
    q3, q7 = tl.split(e1c1)
    c0, c8 = tl.split(q0)
    c4, c12 = tl.split(q4)
    c2, c10 = tl.split(q2)
    c6, c14 = tl.split(q6)
    c1, c9 = tl.split(q1)
    c5, c13 = tl.split(q5)
    c3, c11 = tl.split(q3)
    c7, c15 = tl.split(q7)
    return c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15


@triton.jit
def _chunk_x(SCORE, APE, s_cur, k, d, C):
    # [DB, 16] scores (+ ape) of candidate rows k * 16 + [0, 16).
    offs, ape_offs = _chunk_offsets(s_cur, k, d, C, 16)
    return tl.load(SCORE + offs) + tl.load(APE + ape_offs)


@triton.jit
def _chunked_stats(SCORE, APE, s_cur, d, C, R: tl.constexpr, NC: tl.constexpr):
    # The softmax's max and sum over the R candidates of one slot (no
    # overlap), NC chunks of 16 rows per step, loaded before they're used.
    m = tl.full(d.shape, -3.4028234663852886e38, tl.float32)
    for k0 in range(0, R // 16, NC):
        xs = ()
        for c in tl.static_range(NC):
            xs += (_chunk_x(SCORE, APE, s_cur, k0 + c, d, C),)
        for c in tl.static_range(NC):
            # The max is exact: any order gives native's.
            chunk_max = tl.max(xs[c], axis=1)
            m = tl.where(m < chunk_max, chunk_max, m)
    s = tl.zeros(d.shape, tl.float32)
    for k0 in range(0, R // 16, NC):
        xs = ()
        for c in tl.static_range(NC):
            xs += (_chunk_x(SCORE, APE, s_cur, k0 + c, d, C),)
        for c in tl.static_range(NC):
            e = _unstack16(libdevice.exp(xs[c] - m[:, None]))
            for i in tl.static_range(16):
                s = s + e[i]
    return m, s


# -- RMSNorm and RoPE -------------------------------------------------------


@triton.jit
def _rstd(x, eps, BM: tl.constexpr, D: tl.constexpr, LF: tl.constexpr):
    # [BM, D] fp32 -> [BM]: the fused forward's rstd, LF lanes per row, lane
    # c holding vectors c, c + LF, .. of 8.
    NV: tl.constexpr = D // (8 * LF)
    s = tl.zeros([BM, LF], tl.float32)
    if NV == 1:
        v = tl.reshape(x, [BM, LF, 8])
        s = fma_chain(v, v, s, BM, LF, 8)
    else:
        v0, v1 = tl.split(tl.permute(tl.reshape(x, [BM, 2, LF, 8]), (0, 2, 3, 1)))
        s = fma_chain(v0, v0, s, BM, LF, 8)
        s = fma_chain(v1, v1, s, BM, LF, 8)
    ms = tl.math.div_rn(row_sum(s, BM, LF), tl.full([BM], D, tl.float32))
    return rsqrt_approx_ftz(ms + eps)


@triton.jit
def _rope(y, pos, CACHE, conj, BM: tl.constexpr, D: tl.constexpr, F: tl.constexpr):
    # [BM, D] bf16 with each pair of the last 2F channels multiplied, as a
    # complex number in fp32, by the cache at pos (by its conjugate with
    # conj), as ATen compiles it: (fma(a, c, -(b * d)), fma(b, c, a * d)).
    ya, yb = tl.split(tl.reshape(y, [BM, D // 2, 2]))
    k = tl.arange(0, D // 2) - (D // 2 - F)
    rope = (k >= 0)[None, :]
    offs = pos[:, None] * (2 * F) + 2 * tl.where(k >= 0, k, 0)[None, :]
    c = tl.load(CACHE + offs, mask=rope, other=0.0)
    s = tl.load(CACHE + offs + 1, mask=rope, other=0.0)
    if conj:
        s = -s
    a = ya.to(tl.float32)
    b = yb.to(tl.float32)
    ra = tl.fma(a, c, -(b * s)).to(y.dtype)
    rb = tl.fma(b, c, a * s).to(y.dtype)
    out = tl.join(tl.where(rope, ra, ya), tl.where(rope, rb, yb))
    return tl.reshape(out, [BM, D])


@triton.jit
def _norm_rope(
    y,
    rows,
    rmask,
    W,
    POS,
    START,
    CACHE,
    OUT,
    RSTD,
    eps,
    BM: tl.constexpr,
    D: tl.constexpr,
    LF: tl.constexpr,
    F: tl.constexpr,
):
    # y: [BM, D] bf16 pooled rows -> OUT (normalized and rotated), RSTD.
    cols = tl.arange(0, D)
    x = y.to(tl.float32)
    rstd = _rstd(x, eps, BM, D, LF)
    w = tl.load(W + cols).to(tl.float32)
    normed = ((x * rstd[:, None]) * w[None, :]).to(tl.bfloat16)
    start = tl.load(START + rows, mask=rmask, other=0)
    pos = tl.load(POS + start, mask=rmask, other=0)
    out = _rope(normed, pos, CACHE, False, BM, D, F)
    m2 = rmask[:, None] & (cols < D)[None, :]
    tl.store(OUT + rows[:, None] * D + cols[None, :], out, mask=m2)
    tl.store(RSTD + rows, rstd, mask=rmask)


# -- forward ------------------------------------------------------------------


@triton.jit
def _forward_overlap_kernel(
    KV,
    SCORE,
    APE,
    POS,
    START,
    FIRST,
    W,
    CACHE,
    OUT,
    Y,
    RSTD,
    eps,
    G,
    C,
    D: tl.constexpr,
    R: tl.constexpr,
    F: tl.constexpr,
    LF: tl.constexpr,
):
    # One slot per program, all D channels: pool, then norm and rope.
    h = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    s_cur, s_prev, _, valid_prev = _slot(START, FIRST, h, G)
    xs, kvs = _overlap_rows(KV, SCORE, APE, s_prev, s_cur, valid_prev, d, C, D, R)
    ps = _softmax(xs, 2 * R)
    # ATen's sum over the 2R rows: accumulator i takes rows i, i + 4.
    a0 = tl.zeros([D], tl.float32)
    a1 = tl.zeros([D], tl.float32)
    a2 = tl.zeros([D], tl.float32)
    a3 = tl.zeros([D], tl.float32)
    for j in tl.static_range(2 * R):
        prod = kvs[j] * ps[j]
        if j % 4 == 0:
            a0 = a0 + prod
        elif j % 4 == 1:
            a1 = a1 + prod
        elif j % 4 == 2:
            a2 = a2 + prod
        else:
            a3 = a3 + prod
    y = (((a0 + a1) + a2) + a3).to(tl.bfloat16)
    tl.store(Y + h * D + d, y)
    rows = h + tl.arange(0, 1)
    _norm_rope(
        tl.reshape(y, [1, D]),
        rows,
        rows < G,
        W,
        POS,
        START,
        CACHE,
        OUT,
        RSTD,
        eps,
        1,
        D,
        LF,
        F,
    )


@triton.jit
def _pool_chunked_kernel(
    KV,
    SCORE,
    APE,
    START,
    Y,
    MAX,
    SUM,
    C,
    D: tl.constexpr,
    R: tl.constexpr,
    DB: tl.constexpr,
    NC: tl.constexpr,
):
    # Slot h's pooled y at DB channels, R candidates (no overlap), as bf16,
    # and the softmax's max and sum, which the backward reuses.
    h = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * DB + tl.arange(0, DB)
    s_cur = tl.load(START + h).to(tl.int64)
    m, s = _chunked_stats(SCORE, APE, s_cur, d, C, R, NC)
    tl.store(MAX + h * D + d, m)
    tl.store(SUM + h * D + d, s)
    # Warp w's accumulator i takes rows w + 4 i + 16 k: column 4 i + w of acc.
    acc = tl.zeros([DB, 16], tl.float32)
    for k0 in range(0, R // 16, NC):
        xs = ()
        kvs = ()
        for c in tl.static_range(NC):
            xs += (_chunk_x(SCORE, APE, s_cur, k0 + c, d, C),)
            offs, ape_offs = _chunk_offsets(s_cur, k0 + c, d, C, 16)
            kvs += (tl.load(KV + offs),)
        for c in tl.static_range(NC):
            p = tl.math.div_rn(libdevice.exp(xs[c] - m[:, None]), s[:, None])
            acc = acc + kvs[c] * p
    a = _unstack16(acc)
    w0 = ((a[0] + a[4]) + a[8]) + a[12]
    w1 = ((a[1] + a[5]) + a[9]) + a[13]
    w2 = ((a[2] + a[6]) + a[10]) + a[14]
    w3 = ((a[3] + a[7]) + a[11]) + a[15]
    tl.store(Y + h * D + d, ((w0 + w2) + (w1 + w3)).to(tl.bfloat16))


@triton.jit
def _norm_kernel(
    Y,
    W,
    POS,
    START,
    CACHE,
    OUT,
    RSTD,
    eps,
    G,
    D: tl.constexpr,
    F: tl.constexpr,
    LF: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < G
    cols = tl.arange(0, D)
    y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=rmask[:, None], other=0.0)
    _norm_rope(y, rows, rmask, W, POS, START, CACHE, OUT, RSTD, eps, BM, D, LF, F)


# -- backward -----------------------------------------------------------------


@triton.jit
def _rows_in_order(acc, TR: tl.constexpr, D: tl.constexpr):
    # [TR, D] -> the sum of its rows in order, TR in {2, 8}.
    if TR == 2:
        r0, r1 = tl.split(tl.permute(acc, (1, 0)))
        return r0 + r1
    else:
        u = tl.permute(tl.reshape(acc, [2, 2, 2, D]), (3, 0, 1, 2))
        c0, c1 = tl.split(u)
        b00, b01 = tl.split(c0)
        b10, b11 = tl.split(c1)
        r0, r4 = tl.split(b00)
        r2, r6 = tl.split(b01)
        r1, r5 = tl.split(b10)
        r3, r7 = tl.split(b11)
        return ((((((r0 + r1) + r2) + r3) + r4) + r5) + r6) + r7


@triton.jit
def _norm_backward_kernel(
    Y,
    RSTD,
    GRAD,
    W,
    START,
    POS,
    CACHE,
    DX,
    PART,
    TMAX,
    G,
    NPROG,
    grad_strides,
    D: tl.constexpr,
    F: tl.constexpr,
    LB: tl.constexpr,
    TR: tl.constexpr,
):
    # Program b is the fused RMSNorm backward's block b: row tiles b, b +
    # NPROG, .. of TR rows. Writes the norm input's gradient (bf16), the
    # weight gradient's partial, and the last of its slots after slot 0 that
    # doesn't start at 0 (TMAX, for the fixup kernel).
    pid = tl.program_id(0)
    cols = tl.arange(0, D)
    w = tl.load(W + cols).to(tl.float32)[None, :]
    acc = tl.zeros([TR, D], tl.float32)
    last = tl.zeros([TR], tl.int64)
    for t in range(pid, tl.cdiv(G, TR), NPROG):
        rows = t.to(tl.int64) * TR + tl.arange(0, TR)
        rmask = rows < G
        m2 = rmask[:, None] & (cols < D)[None, :]
        x = tl.load(Y + rows[:, None] * D + cols[None, :], mask=m2, other=0.0)
        x = x.to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)[:, None]
        start = tl.load(START + rows, mask=rmask, other=0)
        pos = tl.load(POS + start, mask=rmask, other=0)
        g = tl.load(
            GRAD + rows[:, None] * grad_strides[0] + cols[None, :] * grad_strides[1],
            mask=m2,
            other=0.0,
        )
        dy = _rope(g, pos, CACHE, True, TR, D, F).to(tl.float32)
        xh = x * rstd
        wdy = dy * w
        s = fma_chain(
            tl.reshape(xh, [TR, LB, 8]),
            tl.reshape(wdy, [TR, LB, 8]),
            tl.zeros([TR, LB], tl.float32),
            TR,
            LB,
            8,
        )
        mean = tl.math.div_rn(row_sum(s, TR, LB), tl.full([TR], D, tl.float32))
        dx = tl.fma(-xh, mean[:, None], wdy) * rstd
        tl.store(DX + rows[:, None] * D + cols[None, :], dx.to(tl.bfloat16), mask=m2)
        # Rows past G add fma(0, 0, acc) == acc.
        acc = tl.fma(dy, xh, acc)
        last = tl.maximum(last, tl.where(rmask & (rows >= 1) & (start != 0), rows, 0))
    tl.store(PART + pid.to(tl.int64) * D + cols, _rows_in_order(acc, TR, D))
    tl.store(TMAX + pid, tl.max(last, axis=0))


@triton.jit
def _put(OUT, SCR, g, s_g, r, ch, val, enable, R: tl.constexpr, C):
    # Gathered row r of slot g (token s_g + r) at channels ch: past token R
    # the token's gradient itself (index_put's 0 + val); below it slot g's
    # scratch row, which the fixup kernel adds in slot order.
    t = s_g + r
    ok = ch >= 0
    tl.store(OUT + t * C + ch, val + 0.0, mask=ok & enable & (t >= R))
    tl.store(SCR + (g * R + t) * C + ch, val, mask=ok & enable & (t < R))


@triton.jit
def _zero_rows(GKV, GSC, lo, hi, ch, C, ZR: tl.constexpr):
    for r0 in range(lo, hi, ZR):
        rows = r0 + tl.arange(0, ZR).to(tl.int64)
        m = (rows < hi)[:, None] & (ch >= 0)[None, :]
        offs = rows[:, None] * C + ch[None, :]
        zero = tl.zeros(offs.shape, tl.float32)
        tl.store(GKV + offs, zero, mask=m)
        tl.store(GSC + offs, zero, mask=m)


@triton.jit
def _zero_gap(GKV, GSC, h, s_cur, s_prev, s_next, G, L, ch, C, R, ZR):
    # Tokens past R in no group: after a slot that starts past the previous
    # one, up to the next slot's start (or L); before slot 0 past R.
    lo = tl.maximum(s_cur + R, R)
    hi = tl.where((h + 1 < G) & (s_next > s_cur), s_next, L)
    if (h == 0) | (s_cur > s_prev):
        _zero_rows(GKV, GSC, lo, hi, ch, C, ZR)
    if h == 0:
        _zero_rows(GKV, GSC, s_cur * 0 + R, s_cur, ch, C, ZR)


@triton.jit
def _pool_backward_overlap_kernel(
    KV,
    SCORE,
    APE,
    START,
    FIRST,
    DX,
    GKV,
    GSC,
    SKV,
    SSC,
    G,
    L,
    C,
    D: tl.constexpr,
    R: tl.constexpr,
    DB: tl.constexpr,
    ZR: tl.constexpr,
):
    # Softmax unit h (slot h's 2R candidates) at DB channels: the gradients
    # of the previous slot's rows at channels d and of slot h's at D + d.
    h = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * DB + tl.arange(0, DB)
    s_cur, s_prev, s_next, valid_prev = _slot(START, FIRST, h, G)
    xs, kvs = _overlap_rows(KV, SCORE, APE, s_prev, s_cur, valid_prev, d, C, D, R)
    ps = _softmax(xs, 2 * R)
    dy = tl.load(DX + h * D + d).to(tl.float32)
    ts = ()
    S = tl.zeros([DB], tl.float32)
    for j in tl.static_range(2 * R):
        t = (dy * kvs[j]) * ps[j]
        ts += (t,)
        S = S + t
    for j in tl.static_range(2 * R):
        g_kv = dy * ps[j]
        g_x = tl.fma(-ps[j], S, ts[j])
        if j < R:
            # masked candidates' rows feed nothing: +0
            g_kv = tl.where(valid_prev, g_kv, 0.0)
            g_x = tl.where(valid_prev, g_x, 0.0)
            _put(GKV, SKV, h - 1, s_prev, j, d, g_kv, h > 0, R, C)
            _put(GSC, SSC, h - 1, s_prev, j, d, g_x, h > 0, R, C)
        else:
            _put(GKV, SKV, h, s_cur, j - R, D + d, g_kv, True, R, C)
            _put(GSC, SSC, h, s_cur, j - R, D + d, g_x, True, R, C)
    # The last slot's rows at channels d feed no candidate.
    zero = tl.zeros([DB], tl.float32)
    for r in tl.static_range(R):
        _put(GKV, SKV, h, s_cur, r, d, zero, h == G - 1, R, C)
        _put(GSC, SSC, h, s_cur, r, d, zero, h == G - 1, R, C)
    _zero_gap(GKV, GSC, h, s_cur, s_prev, s_next, G, L, d, C, R, ZR)
    _zero_gap(GKV, GSC, h, s_cur, s_prev, s_next, G, L, D + d, C, R, ZR)


@triton.jit
def _put_rows(OUT, SCR, h, s_cur, k, d, val, R: tl.constexpr, C):
    # _put of slot h's rows k * 16 + [0, 16) at channels d ([DB, 16] val).
    t = s_cur + k * 16 + tl.arange(0, 16)
    offs = t[None, :] * C + d[:, None]
    if s_cur >= R:  # every row past token R
        tl.store(OUT + offs, val + 0.0)
    else:
        tl.store(OUT + offs, val + 0.0, mask=(t >= R)[None, :])
        tl.store(
            SCR + (h * R + t)[None, :] * C + d[:, None], val, mask=(t < R)[None, :]
        )


@triton.jit
def _get_rows(OUT, SCR, h, s_cur, k, d, R: tl.constexpr, C):
    # What _put_rows stored there.
    t = s_cur + k * 16 + tl.arange(0, 16)
    offs = t[None, :] * C + d[:, None]
    if s_cur >= R:
        val = tl.load(OUT + offs)
    else:
        direct = (t >= R)[None, :]
        val = tl.load(OUT + offs, mask=direct, other=0.0)
        scr = tl.load(
            SCR + (h * R + t)[None, :] * C + d[:, None],
            mask=(t < R)[None, :],
            other=0.0,
        )
        val = tl.where(direct, val, scr)
    return val


@triton.jit
def _pool_backward_chunked_kernel(
    KV,
    SCORE,
    APE,
    START,
    FIRST,
    DX,
    MAX,
    SUM,
    GKV,
    GSC,
    SKV,
    SSC,
    G,
    L,
    C,
    D: tl.constexpr,
    R: tl.constexpr,
    DB: tl.constexpr,
    ZR: tl.constexpr,
    NC: tl.constexpr,
):
    # Slot h's R candidates (no overlap) at DB channels, from the forward's
    # softmax max and sum. The pass that sums S stores p where score's
    # gradient goes; the next reads it back.
    h = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * DB + tl.arange(0, DB)
    s_cur, s_prev, s_next, _ = _slot(START, FIRST, h, G)
    m = tl.load(MAX + h * D + d)
    s = tl.load(SUM + h * D + d)
    dy = tl.load(DX + h * D + d).to(tl.float32)[:, None]
    S = tl.zeros([DB], tl.float32)
    for k0 in range(0, R // 16, NC):
        xs = ()
        kvs = ()
        for c in tl.static_range(NC):
            xs += (_chunk_x(SCORE, APE, s_cur, k0 + c, d, C),)
            offs, ape_offs = _chunk_offsets(s_cur, k0 + c, d, C, 16)
            kvs += (tl.load(KV + offs),)
        for c in tl.static_range(NC):
            p = tl.math.div_rn(libdevice.exp(xs[c] - m[:, None]), s[:, None])
            t = _unstack16((dy * kvs[c]) * p)
            for i in tl.static_range(16):
                S = S + t[i]
            _put_rows(GKV, SKV, h, s_cur, k0 + c, d, dy * p, R, C)
            _put_rows(GSC, SSC, h, s_cur, k0 + c, d, p, R, C)
    for k0 in range(0, R // 16, NC):
        ps = ()
        kvs = ()
        for c in tl.static_range(NC):
            ps += (_get_rows(GSC, SSC, h, s_cur, k0 + c, d, R, C),)
            offs, ape_offs = _chunk_offsets(s_cur, k0 + c, d, C, 16)
            kvs += (tl.load(KV + offs),)
        for c in tl.static_range(NC):
            t = (dy * kvs[c]) * ps[c]
            g_x = tl.fma(-ps[c], S[:, None], t)
            _put_rows(GSC, SSC, h, s_cur, k0 + c, d, g_x, R, C)
    _zero_gap(GKV, GSC, h, s_cur, s_prev, s_next, G, L, d, C, R, ZR)


@triton.jit
def _ape_kernel(
    START,
    GSC,
    SSC,
    OUT,
    PART,
    g0,
    n,
    stride,
    part_strides,
    C,
    R: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    MODE: tl.constexpr,
):
    # CTA z of ATen's sum over the slots g0 + [0, n) of the gathered score
    # gradient [G, R * C], for CB columns (one candidate row r): warp y visits
    # slots y + z * BH + (4 j + i) * stride into its accumulator i. MODE 0:
    # partials; 1: the sum is final; 2: added onto OUT (a later row piece).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    r = cols // C
    c = cols % C
    z = tl.program_id(1)
    k = tl.arange(0, 4 * BH)
    first = k % BH + z * BH + (k // BH) * stride
    acc = tl.zeros([4 * BH, CB], tl.float32)
    for j in range(0, tl.cdiv(n, 4 * stride)):
        slot = first + 4 * j * stride
        smask = slot < n
        g = (g0 + slot).to(tl.int64)
        tok = tl.load(START + g, mask=smask, other=0).to(tl.int64)[:, None] + r[None, :]
        direct = smask[:, None] & (tok >= R)
        val = tl.load(GSC + tok * C + c[None, :], mask=direct, other=0.0)
        scr = tl.load(
            SSC + (g[:, None] * R + tok) * C + c[None, :],
            mask=smask[:, None] & (tok < R),
            other=0.0,
        )
        acc = acc + tl.where(direct, val, scr)
    acc = tl.reshape(acc, [4, BH, CB])
    i = tl.arange(0, 4)[:, None, None]
    a0 = tl.sum(tl.where(i == 0, acc, 0.0), axis=0)
    a1 = tl.sum(tl.where(i == 1, acc, 0.0), axis=0)
    a2 = tl.sum(tl.where(i == 2, acc, 0.0), axis=0)
    a3 = tl.sum(tl.where(i == 3, acc, 0.0), axis=0)
    cmask = cols < R * C
    if MODE == 0:
        store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)
    else:
        total = warp_tree(((a0 + a1) + a2) + a3, BH, CB)
        if MODE == 2:
            total = tl.load(OUT + cols, mask=cmask, other=0.0) + total
        tl.store(OUT + cols, total, mask=cmask)


@triton.jit
def _fixup_kernel(
    START,
    TMAX,
    SKV,
    SSC,
    GKV,
    GSC,
    G,
    NPROG,
    C,
    R: tl.constexpr,
    CB: tl.constexpr,
    U: tl.constexpr,
    STAGES: tl.constexpr,
):
    # Token t < R of kv's (program_id(2) == 0) or score's gradient:
    # index_put's sum from +0, in slot order, of the scratch rows of the slots
    # that read t: slot 0 if it covers t, then slots T0, T0 + 1, .., where
    # T0 - 1 is the last slot after slot 0 that doesn't start at 0 (so every
    # slot from T0 starts at 0 and reads all of [0, R)). U rows per step,
    # prefetched STAGES steps ahead: the sum is one dependent chain per
    # element.
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * CB + tl.arange(0, CB)
    cmask = cols < C
    if tl.program_id(2) == 0:
        scr = SKV
        out = GKV
    else:
        scr = SSC
        out = GSC
    last = tl.zeros([1024], tl.int64)
    for b0 in range(0, NPROG, 1024):
        b = b0 + tl.arange(0, 1024)
        last = tl.maximum(last, tl.load(TMAX + b, mask=b < NPROG, other=0))
    t0 = (tl.max(last, axis=0) + 1).to(tl.int32)
    covered = tl.load(START).to(tl.int64) <= t
    acc = tl.zeros([CB], tl.float32)
    acc = acc + tl.load(scr + t * C + cols, mask=cmask & covered, other=0.0)
    step = R * C
    p = scr + (t0.to(tl.int64) * R + t) * C + cols
    # Slots past G load +0, which leaves acc unchanged.
    for g0 in tl.range(t0, G, U, num_stages=STAGES):
        vals = ()
        for u in tl.static_range(U):
            vals += (tl.load(p + u * step, mask=cmask & (g0 + u < G), other=0.0),)
        for u in tl.static_range(U):
            acc = acc + vals[u]
        p += U * step
    tl.store(out + t * C + cols, acc, mask=cmask)


# -- host ---------------------------------------------------------------------


def covers(
    kv_LC,
    score_LC,
    ape_RC,
    positions_L,
    start_G,
    first_G,
    norm_weight_D,
    rope_cache_PF,
    *,
    overlap,
    head_dim,
    rope_head_dim,
    dtype,
) -> bool:
    """Whether these kernels take the inputs (see README.md)."""
    tensors = (
        kv_LC,
        score_LC,
        ape_RC,
        positions_L,
        start_G,
        first_G,
        norm_weight_D,
        rope_cache_PF,
    )
    if not all(t.is_cuda and t.is_contiguous() for t in tensors):
        return False
    if kv_LC.dim() != 2 or ape_RC.dim() != 2 or rope_cache_PF.dim() != 2:
        return False
    num_tokens, c = kv_LC.shape
    ratio = ape_RC.shape[0]
    if (ratio, overlap) not in ((4, True), (128, False)):
        return False
    return (
        kv_LC.dtype == score_LC.dtype == ape_RC.dtype == torch.float32
        and score_LC.shape == kv_LC.shape
        and head_dim in (128, 512)
        and c == (2 * head_dim if overlap else head_dim)
        and ape_RC.shape == (ratio, c)
        and num_tokens >= ratio
        and positions_L.dtype == torch.int64
        and positions_L.shape == (num_tokens,)
        and start_G.dtype == torch.int32
        and start_G.dim() == 1
        and start_G.shape[0] >= 1
        and first_G.dtype == torch.bool
        and first_G.shape == start_G.shape
        and dtype == torch.bfloat16
        and norm_weight_D.dtype == torch.bfloat16
        and norm_weight_D.shape == (head_dim,)
        and rope_head_dim == 64
        and rope_cache_PF.dtype == torch.complex64
        and rope_cache_PF.shape[1] * 2 == rope_head_dim
        and not rope_cache_PF.requires_grad
    )


def _sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def forward(
    kv_LC,
    score_LC,
    ape_RC,
    positions_L,
    start_G,
    first_G,
    norm_weight_D,
    rope_cache_PF,
    *,
    norm_eps,
    overlap,
    head_dim,
):
    """``(out_GD, y_GD, rstd_G, max_GD, sum_GD)``: the output, then for the
    backward the pooled bf16 rows (the norm's input), the norm's rstd, and
    without overlap the softmax's max and sum (empty with overlap, whose
    backward recomputes them)."""
    num_slots = start_G.shape[0]
    c = kv_LC.shape[1]
    ratio = ape_RC.shape[0]
    dev = kv_LC.device
    out = torch.empty(num_slots, head_dim, device=dev, dtype=torch.bfloat16)
    y = torch.empty(num_slots, head_dim, device=dev, dtype=torch.bfloat16)
    rstd = torch.empty(num_slots, device=dev, dtype=torch.float32)
    stats_shape = (0,) if overlap else (num_slots, head_dim)
    max_GD = torch.empty(stats_shape, device=dev, dtype=torch.float32)
    sum_GD = torch.empty(stats_shape, device=dev, dtype=torch.float32)
    cache = torch.view_as_real(rope_cache_PF)
    f = rope_cache_PF.shape[1]
    lf = forward_lanes(head_dim)
    if overlap:
        _forward_overlap_kernel[(num_slots,)](
            kv_LC,
            score_LC,
            ape_RC,
            positions_L,
            start_G,
            first_G,
            norm_weight_D,
            cache,
            out,
            y,
            rstd,
            norm_eps,
            num_slots,
            c,
            D=head_dim,
            R=ratio,
            F=f,
            LF=lf,
            num_warps=8 if head_dim == 512 else 4,
            **_LAUNCH,
        )
    else:
        db, warps, nc = _CHUNKED
        _pool_chunked_kernel[(num_slots, head_dim // db)](
            kv_LC,
            score_LC,
            ape_RC,
            start_G,
            y,
            max_GD,
            sum_GD,
            c,
            D=head_dim,
            R=ratio,
            DB=db,
            NC=nc,
            num_warps=warps,
            **_LAUNCH,
        )
        bm = 4
        _norm_kernel[(triton.cdiv(num_slots, bm),)](
            y,
            norm_weight_D,
            positions_L,
            start_G,
            cache,
            out,
            rstd,
            norm_eps,
            num_slots,
            D=head_dim,
            F=f,
            LF=lf,
            BM=bm,
            num_warps=4,
            **_LAUNCH,
        )
    return out, y, rstd, max_GD, sum_GD


def backward(
    grad_GD,
    kv_LC,
    score_LC,
    ape_RC,
    positions_L,
    start_G,
    first_G,
    norm_weight_D,
    rope_cache_PF,
    y_GD,
    rstd_G,
    max_GD,
    sum_GD,
    *,
    overlap,
    head_dim,
):
    """``(grad_kv_LC, grad_score_LC, grad_ape_RC, grad_norm_weight_D)``."""
    num_slots = start_G.shape[0]
    num_tokens, c = kv_LC.shape
    ratio = ape_RC.shape[0]
    dev = kv_LC.device
    f = rope_cache_PF.shape[1]
    cache = torch.view_as_real(rope_cache_PF)
    # Norm backward: the fused kernel's persistent grid.
    lb = backward_lanes(head_dim, 2)
    tile = 128 // lb
    nprog = weight_grad_programs(num_slots, head_dim, _sm_count(dev))
    dx = torch.empty(num_slots, head_dim, device=dev, dtype=torch.bfloat16)
    part = torch.empty(nprog, head_dim, device=dev, dtype=torch.float32)
    tmax = torch.empty(nprog, device=dev, dtype=torch.int64)
    _norm_backward_kernel[(nprog,)](
        y_GD,
        rstd_G,
        grad_GD,
        norm_weight_D,
        start_G,
        positions_L,
        cache,
        dx,
        part,
        tmax,
        num_slots,
        nprog,
        grad_GD.stride(),
        D=head_dim,
        F=f,
        LB=lb,
        TR=tile,
        num_warps=4,
        **_LAUNCH,
    )
    grad_w = torch.empty_like(norm_weight_D)
    cols, threads = reduce_rows_layout(nprog, head_dim)
    reduce_rows_kernel[(head_dim // cols,)](
        part,
        grad_w,
        nprog,
        head_dim,
        COLS=cols,
        THREADS=threads,
        num_warps=threads // 32,
        **_LAUNCH,
    )
    # Pool backward.
    grad_kv = torch.empty_like(kv_LC)
    grad_score = torch.empty_like(score_LC)
    scr_kv = torch.empty(num_slots, ratio, c, device=dev, dtype=torch.float32)
    scr_score = torch.empty(num_slots, ratio, c, device=dev, dtype=torch.float32)
    args = (
        kv_LC,
        score_LC,
        ape_RC,
        start_G,
        first_G,
        dx,
        *(() if overlap else (max_GD, sum_GD)),
        grad_kv,
        grad_score,
        scr_kv,
        scr_score,
        num_slots,
        num_tokens,
        c,
    )
    if overlap:
        db, warps = _OVERLAP_BACKWARD
        _pool_backward_overlap_kernel[(num_slots, head_dim // db)](
            *args, D=head_dim, R=ratio, DB=db, ZR=16, num_warps=warps, **_LAUNCH
        )
    else:
        db, warps, nc = _CHUNKED
        _pool_backward_chunked_kernel[(num_slots, head_dim // db)](
            *args,
            D=head_dim,
            R=ratio,
            DB=db,
            ZR=16,
            NC=nc,
            num_warps=warps,
            **_LAUNCH,
        )
    # ape's gradient: ATen's sum over the slots of [G, R * C].
    grad_ape = torch.empty_like(ape_RC)
    width = ratio * c
    cb = 128
    for i, (g0, n) in enumerate(row_pieces(num_slots, width, element_size=4)):
        height, ctas, stride = column_sum_config(n, width, dev)
        apart = partials(1, width, height, ctas, dev) if ctas > 1 else None
        mode = 0 if ctas > 1 else (1 if i == 0 else 2)
        _ape_kernel[(width // cb, ctas)](
            start_G,
            grad_score,
            scr_score,
            grad_ape,
            apart,
            g0,
            n,
            stride,
            (0, 0, 0, 0) if apart is None else apart.stride(),
            c,
            R=ratio,
            BH=height,
            CB=cb,
            MODE=mode,
            num_warps=4,
            **_LAUNCH,
        )
        if ctas > 1:
            combine(apart, grad_ape.view(1, width), ctas, accumulate=i > 0)
    # kv's and score's sums in separate programs.
    cbf, fu, fst, fw = _FIXUP[overlap]
    _fixup_kernel[(ratio, triton.cdiv(c, cbf), 2)](
        start_G,
        tmax,
        scr_kv,
        scr_score,
        grad_kv,
        grad_score,
        num_slots,
        nprog,
        c,
        R=ratio,
        CB=cbf,
        U=fu,
        STAGES=fst,
        num_warps=fw,
        **_LAUNCH,
    )
    return grad_kv, grad_score, grad_ape, grad_w
