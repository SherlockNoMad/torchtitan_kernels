# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``inkling2_block_mix`` that match its native reference
bit for bit on the validated environment below.

Native (eager) runs one ATen kernel per op, forward and backward, in fp32:
the partial block's RMSNorm, a ``[T, Q, D]`` product and a sum over D per
state (the B block snapshots, then the normed partial block) for the scores,
the scale, the warp softmax over the M = B + 1 states, and a multiply and an
add per state for the output. These kernels compute the same values with the
same roundings, in the same order, without materializing any ``[T, Q, D]``
intermediate but the output:

- Row sums over D (the variance's mean and backward the rstd's gradient,
  over T rows; the scores and backward the probabilities' gradients, over
  T * Q rows) add as ATen's reduction of a contiguous fp32 ``[R, D]`` does
  (Reduce.cuh, vectorized along the row): W lanes per row
  (512 / min(last_pow2(R), 16), so 32 from 16 rows); lane x adds the 16-byte
  vectors x, x + W, ... into 4 accumulators, one per element, each from +0;
  then ((a0 + a1) + a2) + a3; then a halving tree over the W lanes.
- Forward: ``var = sum(p * p) * factor`` (MeanOps: factor = T / (T * D) in
  fp32), ``rstd = rsqrt.approx(var + eps)`` (ATen's rsqrt),
  ``normed = p * rstd``; per state s and query q, ``score = sum(s * q)``;
  ``probs = softmax(score * fl(D ** -0.5))`` over the M states as ATen's warp
  softmax does (P = next_pow2(M) lanes, the rest padded, ``exp(x - max)``
  with CUDA's ``expf``, a halving-tree sum from +0, IEEE division);
  ``out = (((probs_0 * s_0) + probs_1 * s_1) + ...)``, one rounding each.
- Backward (autograd's order): per state, ``grad_probs = sum(g * s)``; ATen's
  softmax backward, ``tmp = grad_probs * probs``,
  ``grad_scaled = tmp - probs * sum(tmp)`` (the sum a halving tree from +0,
  then nvcc's contraction), ``grad_score = grad_scaled * fl(D ** -0.5)``.
  Each state's gradient adds its two contributions, ``g * probs`` and
  ``grad_score * q``, each first summed over the Q queries for Q = 3 (ATen's
  reduction over a strided dim: query q into accumulator q from +0, then
  chained). The normed partial block's gradient then runs the RMSNorm's
  backward: ``grad_rstd = sum(grad_normed * p)`` (a row sum),
  ``grad_var = ((-0.5 * grad_rstd) * ((rstd * rstd) * rstd)) * fl(1 / D)``,
  and ``grad_p = (grad_normed * rstd) + grad_var * (2 p)``, cast to the
  partial block's dtype.
- The query's gradient: per state, the sum over T of ``grad_score * s`` in
  the order of ATen's reduction over dim 0 of a contiguous fp32
  ``[T, Q * D]`` (``kernels/triton/column_sum_order.py``); then the M sums
  added in the order autograd accumulates them, the last state's first.

The row sums use ``kernels/triton/row_sum_order.py``'s ``lane_chain`` and
``mean_factor``. That module models 16 rows or more; with fewer, ATen widens a
row to 64 to 512 lanes in one halving tree, which ``row_lanes`` and ``_tree``
model. Those two, ``_rsqrt``, ``_chunk`` and ``_pick`` are copies of
``attention_residual``'s (``kernels/triton/attention_residual/kernels.py``).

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
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, mean_factor

_VEC = 4  # fp32 elements per 16-byte vector in ATen's row sums
_MAX_THREADS = 512  # ATen's reduction block for fp32
MAX_BLOCKS = 8  # block-snapshot pointers a kernel takes
QUERIES = (1, 3)  # the call sites' query counts


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_lanes(num_rows: int, dim: int) -> int | None:
    """Lanes per row of ATen's sum over dim of a contiguous fp32
    ``[num_rows, dim]`` (Reduce.cuh's setReduceConfig, vectorized input), or
    None where ATen splits a row across warps."""
    vectors = dim // _VEC
    d0 = _last_pow2(vectors) if vectors < _MAX_THREADS else _MAX_THREADS
    d1 = _last_pow2(num_rows) if num_rows < _MAX_THREADS else _MAX_THREADS
    width = min(d0, 32)
    height = min(d1, _MAX_THREADS // width)
    width = min(d0, _MAX_THREADS // height)
    if -(-dim // width) >= min(height * 16, 256):
        return None
    return width


def _fp32(x: float) -> float:
    return float(np.float32(x))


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
    return _tree(lane_chain(tl.reshape(acc, [BR, W * 4]), BR, W, 4), BR, W)


@triton.jit
def _chunk(k, W: tl.constexpr, D: tl.constexpr):
    # the columns of each lane's k-th vector, [W, 4], and their mask
    c = (k * W + tl.arange(0, W)[:, None]) * 4 + tl.arange(0, 4)[None, :]
    return c, c < D


@triton.jit
def _pick(x, sel, axis: tl.constexpr):
    # the selected element along axis, exactly: x + -0 is x for every x,
    # signed zeros included
    return tl.sum(tl.where(sel, x, -0.0), axis=axis)


@triton.jit
def _block(S0, S1, S2, S3, S4, S5, S6, S7, b: tl.constexpr):
    # block snapshot b's pointer
    p = S0
    if b == 1:
        p = S1
    if b == 2:
        p = S2
    if b == 3:
        p = S3
    if b == 4:
        p = S4
    if b == 5:
        p = S5
    if b == 6:
        p = S6
    if b == 7:
        p = S7
    return p


@triton.jit
def _scores_kernel(
    QUERY,
    PART,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    RSTD,
    SCORE,
    T,
    factor,
    eps,
    D: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NB: tl.constexpr,
    WV: tl.constexpr,
    WS: tl.constexpr,
    BT: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Per token: the partial block's rstd (a row sum over T rows, WV lanes),
    # then each state's score for each query (row sums over T * Q rows, WS
    # lanes).
    M: tl.constexpr = NB + 1
    tok = tl.program_id(0) * BT + tl.arange(0, BT)
    tmask = tok < T
    row = (tok.to(tl.int64) * D)[:, None, None]
    KV: tl.constexpr = (D // 4 + WV - 1) // WV
    acc = tl.zeros([BT, WV, 4], tl.float32)
    for k in tl.range(KV, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, WV, D)
        mask = tmask[:, None, None] & cmask[None]
        x = tl.load(PART + row + c[None], mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    rstd = _rsqrt(_lane_total(acc, BT, WV) * factor + eps)
    tl.store(RSTD + tok, rstd, mask=tmask)
    qi = tl.arange(0, QP)
    qmask = qi < Q
    KS: tl.constexpr = (D // 4 + WS - 1) // WS
    for b in tl.static_range(M):
        acc = tl.zeros([BT, QP, WS, 4], tl.float32)
        for k in tl.range(KS, loop_unroll_factor=UNROLL):
            c, cmask = _chunk(k, WS, D)
            mask = tmask[:, None, None] & cmask[None]
            if b == NB:
                x = tl.load(PART + row + c[None], mask=mask, other=0.0)
                x = x.to(tl.float32) * rstd[:, None, None]
            else:
                ptr = _block(S0, S1, S2, S3, S4, S5, S6, S7, b) + row + c[None]
                x = tl.load(ptr, mask=mask, other=0.0)
            qmask3 = qmask[:, None, None] & cmask[None]
            qv = tl.load(
                QUERY + qi[:, None, None] * D + c[None], mask=qmask3, other=0.0
            )
            acc += x[:, None] * qv[None]
        score = _lane_total(tl.reshape(acc, [BT * QP, WS, 4]), BT * QP, WS)
        offs = (tok[:, None] * Q + qi[None, :]) * M + b
        smask = tmask[:, None] & qmask[None, :]
        tl.store(SCORE + offs, tl.reshape(score, [BT, QP]), mask=smask)


@triton.jit
def _softmax(s, jmask, QP: tl.constexpr, P: tl.constexpr):
    # s: [QP, P] scores (padded states masked) -> ATen's warp softmax per row
    s = tl.where(jmask[None, :], s, float("-inf"))
    e = libdevice.exp(s - tl.max(s, axis=1)[:, None])
    total = _tree(e, QP, P)  # from +0: e >= +0
    return tl.math.div_rn(e, total[:, None])


@triton.jit
def _output_kernel(
    PART,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    RSTD,
    SCORE,
    PROBS,
    OUT,
    scale,
    D: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NB: tl.constexpr,
    P: tl.constexpr,
    DB: tl.constexpr,
):
    # Token t, columns [DB * pid1, DB * (pid1 + 1)): the softmax over the
    # states, then out = ((probs_0 * s_0) + probs_1 * s_1) + ...
    M: tl.constexpr = NB + 1
    t = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, P)
    jmask = j < M
    qi = tl.arange(0, QP)
    qmask = qi < Q
    smask = qmask[:, None] & jmask[None, :]
    soffs = (t * Q + qi[:, None]) * M + j[None, :]
    probs = _softmax(
        tl.load(SCORE + soffs, mask=smask, other=0.0) * scale, jmask, QP, P
    )
    if tl.program_id(1) == 0:
        tl.store(PROBS + soffs, probs, mask=smask)
    cols = tl.program_id(1) * DB + tl.arange(0, DB)
    cmask = cols < D
    rstd = tl.load(RSTD + t)
    out = tl.zeros([QP, DB], tl.float32)
    for b in tl.static_range(M):
        if b == NB:
            x = tl.load(PART + t * D + cols, mask=cmask, other=0.0)
            x = x.to(tl.float32) * rstd
        else:
            ptr = _block(S0, S1, S2, S3, S4, S5, S6, S7, b) + t * D + cols
            x = tl.load(ptr, mask=cmask, other=0.0)
        y = _pick(probs, j[None, :] == b, 1)[:, None] * x[None, :]
        if b == 0:
            out = y
        else:
            out = out + y
    omask = qmask[:, None] & cmask[None, :]
    tl.store(OUT + (t * Q + qi[:, None]) * D + cols[None, :], out, mask=omask)


@triton.jit
def _state_grad(
    GRAD,
    QUERY,
    PROBS,
    GSCORE,
    tok64,
    tmask,
    c,
    cmask,
    b: tl.constexpr,
    D: tl.constexpr,
    Q: tl.constexpr,
    M: tl.constexpr,
    BT: tl.constexpr,
    W: tl.constexpr,
):
    # State b's gradient at the columns c, [BT, W, 4]: g * probs plus
    # grad_score * q, each summed over the queries as native's sum_to does.
    # For Q = 1 there is no sum; otherwise ATen's reduction over a strided
    # dim (query q into accumulator q, from +0, then chained) adds the
    # queries in turn from +0.
    mask = tmask[:, None, None] & cmask[None]
    grad_mix = tl.zeros([BT, W, 4], tl.float32)
    grad_scores = tl.zeros([BT, W, 4], tl.float32)
    for q in tl.static_range(Q):
        tq = tok64 * Q + q
        g = tl.load(GRAD + (tq * D)[:, None, None] + c[None], mask=mask, other=0.0)
        prob = tl.load(PROBS + tq * M + b, mask=tmask, other=0.0)
        grad_score = tl.load(GSCORE + tq * M + b, mask=tmask, other=0.0)
        query = tl.load(QUERY + q * D + c, mask=cmask, other=0.0)
        y_mix = g * prob[:, None, None]
        y_scores = grad_score[:, None, None] * query[None]
        if Q == 1:
            grad_mix = y_mix
            grad_scores = y_scores
        else:
            grad_mix = grad_mix + y_mix
            grad_scores = grad_scores + y_scores
    return grad_mix + grad_scores


@triton.jit
def _backward_kernel(
    QUERY,
    PART,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    GRAD,
    RSTD,
    PROBS,
    GSCORE,
    GPART,
    G0,
    G1,
    G2,
    G3,
    G4,
    G5,
    G6,
    G7,
    T,
    scale,
    inv_d,
    D: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NB: tl.constexpr,
    P: tl.constexpr,
    WV: tl.constexpr,
    WS: tl.constexpr,
    BT: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Per token: each state's probability gradient (row sums over T * Q
    # rows), the softmax backward, each block's gradient, the rstd's gradient
    # (a row sum over T rows) and the partial block's gradient.
    M: tl.constexpr = NB + 1
    tok = tl.program_id(0) * BT + tl.arange(0, BT)
    tmask = tok < T
    tok64 = tok.to(tl.int64)
    row = (tok64 * D)[:, None, None]
    qi = tl.arange(0, QP)
    qmask = qi < Q
    tq_mask = tmask[:, None] & qmask[None, :]
    grow = ((tok64[:, None] * Q + qi[None, :]) * D)[:, :, None, None]
    rstd = tl.load(RSTD + tok, mask=tmask, other=0.0)
    j = tl.arange(0, P)
    jmask = j < M
    KS: tl.constexpr = (D // 4 + WS - 1) // WS
    grad_probs = tl.zeros([BT, QP, P], tl.float32)
    for b in tl.static_range(M):
        acc = tl.zeros([BT, QP, WS, 4], tl.float32)
        for k in tl.range(KS, loop_unroll_factor=UNROLL):
            c, cmask = _chunk(k, WS, D)
            mask = tmask[:, None, None] & cmask[None]
            if b == NB:
                x = tl.load(PART + row + c[None], mask=mask, other=0.0)
                x = x.to(tl.float32) * rstd[:, None, None]
            else:
                ptr = _block(S0, S1, S2, S3, S4, S5, S6, S7, b) + row + c[None]
                x = tl.load(ptr, mask=mask, other=0.0)
            gmask = tq_mask[:, :, None, None] & cmask[None, None]
            g = tl.load(GRAD + grow + c[None, None], mask=gmask, other=0.0)
            acc += g * x[:, None]
        s = _lane_total(tl.reshape(acc, [BT * QP, WS, 4]), BT * QP, WS)
        grad_probs = tl.where(
            (j == b)[None, None, :], tl.reshape(s, [BT, QP])[:, :, None], grad_probs
        )
    # ATen's softmax backward over each (token, query)'s states
    pmask = tq_mask[:, :, None] & jmask[None, None, :]
    poffs = (tok64[:, None, None] * Q + qi[None, :, None]) * M + j[None, None, :]
    probs = tl.load(PROBS + poffs, mask=pmask, other=0.0)
    tmp = grad_probs * probs
    # each lane adds its value to +0 first
    total = tl.reshape(_tree(tl.reshape(tmp + 0.0, [BT * QP, P]), BT * QP, P), [BT, QP])
    # nvcc's fma(-probs, sum, tmp); a multiply negates zeros too (Triton's
    # unary minus is 0 - x)
    grad_score = tl.fma(probs * -1.0, total[:, :, None], tmp) * scale
    tl.store(GSCORE + poffs, grad_score, mask=pmask)
    # the stores above, visible to every thread of the program
    tl.debug_barrier()
    # each block's gradient, and the rstd's gradient (WV lanes)
    KV: tl.constexpr = (D // 4 + WV - 1) // WV
    acc = tl.zeros([BT, WV, 4], tl.float32)
    for k in tl.range(KV, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, WV, D)
        mask = tmask[:, None, None] & cmask[None]
        for b in tl.static_range(M):
            grad_state = _state_grad(
                GRAD, QUERY, PROBS, GSCORE, tok64, tmask, c, cmask, b, D, Q, M, BT, WV
            )
            if b == NB:
                x = tl.load(PART + row + c[None], mask=mask, other=0.0)
                acc += grad_state * x.to(tl.float32)
            else:
                ptr = _block(G0, G1, G2, G3, G4, G5, G6, G7, b) + row + c[None]
                tl.store(ptr, grad_state, mask=mask)
    grad_rstd = _lane_total(acc, BT, WV)
    grad_var = ((grad_rstd * -0.5) * ((rstd * rstd) * rstd)) * inv_d
    for k in tl.range(KV, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, WV, D)
        mask = tmask[:, None, None] & cmask[None]
        grad_normed = _state_grad(
            GRAD, QUERY, PROBS, GSCORE, tok64, tmask, c, cmask, NB, D, Q, M, BT, WV
        )
        x = tl.load(PART + row + c[None], mask=mask, other=0.0).to(tl.float32)
        grad_p = grad_normed * rstd[:, None, None] + grad_var[:, None, None] * (x * 2.0)
        tl.store(GPART + row + c[None], grad_p.to(GPART.dtype.element_ty), mask=mask)


@triton.jit
def _query_grad_partial_kernel(
    PART,
    S0,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    RSTD,
    GSCORE,
    PARTIALS,
    row0,
    n,
    stride,
    ctas_per_warp,
    D: tl.constexpr,
    Q: tl.constexpr,
    NB: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's column sum over n rows (from row0) of state b's
    # product grad_score * s, a [n, Q * D]: warp y adds rows
    # y + z * BH + (4 j + i) * stride into accumulator i.
    M: tl.constexpr = NB + 1
    C: tl.constexpr = Q * D
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    b = tl.program_id(2)
    cmask = cols < C
    d = cols % D
    q = cols // D
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    if b == NB:
        for jj in range(0, tl.cdiv(n, 4 * stride)):
            r = start + 4 * jj * stride
            a0 += _normed_product(
                PART, RSTD, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M
            )
            r = r + stride
            a1 += _normed_product(
                PART, RSTD, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M
            )
            r = r + stride
            a2 += _normed_product(
                PART, RSTD, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M
            )
            r = r + stride
            a3 += _normed_product(
                PART, RSTD, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M
            )
    else:
        S = S0
        if b == 1:
            S = S1
        if b == 2:
            S = S2
        if b == 3:
            S = S3
        if b == 4:
            S = S4
        if b == 5:
            S = S5
        if b == 6:
            S = S6
        if b == 7:
            S = S7
        for jj in range(0, tl.cdiv(n, 4 * stride)):
            r = start + 4 * jj * stride
            a0 += _block_product(S, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M)
            r = r + stride
            a1 += _block_product(S, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M)
            r = r + stride
            a2 += _block_product(S, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M)
            r = r + stride
            a3 += _block_product(S, GSCORE, row0 + r, r < n, d, q, cmask, b, D, Q, M)
    sums = b.to(tl.int64) * C * BH * ctas_per_warp
    store_partials(
        PARTIALS + sums, a0, a1, a2, a3, z, cols, cmask, C, ctas_per_warp, BH, CB
    )


@triton.jit
def _grad_score(GSCORE, rows, rmask, q, b, Q: tl.constexpr, M: tl.constexpr):
    mask = rmask[:, None]
    offs = (rows.to(tl.int64)[:, None] * Q + q[None, :]) * M + b
    return tl.load(GSCORE + offs, mask=mask, other=0.0)


@triton.jit
def _block_product(
    S,
    GSCORE,
    rows,
    rmask,
    d,
    q,
    cmask,
    b,
    D: tl.constexpr,
    Q: tl.constexpr,
    M: tl.constexpr,
):
    # native's query-gradient product for a block: grad_score * s
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(S + rows.to(tl.int64)[:, None] * D + d[None, :], mask=mask, other=0.0)
    return _grad_score(GSCORE, rows, rmask, q, b, Q, M) * x


@triton.jit
def _normed_product(
    PART,
    RSTD,
    GSCORE,
    rows,
    rmask,
    d,
    q,
    cmask,
    b,
    D: tl.constexpr,
    Q: tl.constexpr,
    M: tl.constexpr,
):
    # the same for the normed partial block, normed = p * rstd
    mask = rmask[:, None] & cmask[None, :]
    x = tl.load(
        PART + rows.to(tl.int64)[:, None] * D + d[None, :], mask=mask, other=0.0
    )
    rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)
    x = x.to(tl.float32) * rstd[:, None]
    return _grad_score(GSCORE, rows, rmask, q, b, Q, M) * x


@triton.jit
def _query_grad_final_kernel(SUMS, OUT, C, M: tl.constexpr, CB: tl.constexpr):
    # autograd's accumulation of the states' query gradients, as they
    # arrive: the last state's first
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    acc = tl.load(SUMS + (M - 1) * C + cols, mask=cmask, other=0.0)
    for i in tl.static_range(1, M):
        acc = acc + tl.load(SUMS + (M - 1 - i) * C + cols, mask=cmask, other=0.0)
    tl.store(OUT + cols, acc, mask=cmask)


# No compiler contraction: every multiply and add rounds on its own, as ATen's
# kernels do (the one fma above is nvcc's in the softmax backward).
_LAUNCH = dict(enable_fp_fusion=False)
# (tokens per program, warps, loop unroll) of the row kernels at 32 lanes per
# row, by kernel and query count (tuned at 4k to 64k tokens, 8 blocks); free:
# ATen's order fixes only what each lane adds in turn
ROWS_BLOCK = {
    ("scores", 1): (1, 4, 4),
    ("scores", 3): (8, 4, 4),
    ("backward", 1): (2, 4, 1),
    ("backward", 3): (4, 4, 1),
}
OUTPUT_COLUMNS = 512
# (columns per program, warps) of the query gradient's column sums; free:
# ATen's order fixes only which rows each accumulator adds
COLUMN_SUM_BLOCK = (128, 4)


def _rows_block(lanes_v, lanes_s, kernel, num_queries):
    # below 16 rows ATen gives each row more lanes: one token per program
    if lanes_v == 32 and lanes_s == 32:
        return ROWS_BLOCK[kernel, num_queries]
    return 1, max(lanes_v, lanes_s) // 32, 1


def covers(query, partial_TD, *blocks_TD) -> bool:
    """Whether these kernels take the inputs: an fp32 query ``[D]`` or
    ``[Q, D]`` with Q in QUERIES, an fp32 or bf16 partial block ``[T, D]``
    with T >= 1, and 1 to MAX_BLOCKS fp32 block snapshots ``[T, D]``, all
    contiguous on one CUDA device, with D a multiple of 4 small enough that
    ATen keeps a row in one warp."""
    if not 1 <= len(blocks_TD) <= MAX_BLOCKS:
        return False
    if partial_TD.dim() != 2 or partial_TD.dtype not in (torch.float32, torch.bfloat16):
        return False
    num_tokens, dim = partial_TD.shape
    if query.dtype != torch.float32 or query.dim() not in (1, 2):
        return False
    if query.shape[-1] != dim:
        return False
    num_queries = query.shape[0] if query.dim() == 2 else 1
    if num_queries not in QUERIES or num_tokens < 1 or dim % _VEC != 0:
        return False
    tensors = (query, partial_TD, *blocks_TD)
    if any(
        not t.is_cuda or t.device != partial_TD.device or not t.is_contiguous()
        for t in tensors
    ):
        return False
    if any(b.dtype != torch.float32 or b.shape != partial_TD.shape for b in blocks_TD):
        return False
    return (
        row_lanes(num_tokens, dim) is not None
        and row_lanes(num_tokens * num_queries, dim) is not None
    )


def _shape(query, partial_TD, blocks_TD):
    num_tokens, dim = partial_TD.shape
    num_queries = query.numel() // dim
    return num_tokens, dim, num_queries, len(blocks_TD)


def _block_args(blocks_TD):
    # MAX_BLOCKS pointers of one type; the kernels never read the unused ones
    return [*blocks_TD, *[blocks_TD[0]] * (MAX_BLOCKS - len(blocks_TD))]


def forward(query, partial_TD, *blocks_TD, eps):
    """``out_TQD``, then ``rstd_T`` and ``probs_TQM`` (fp32) for the
    backward."""
    num_tokens, dim, num_queries, num_blocks = _shape(query, partial_TD, blocks_TD)
    states = num_blocks + 1
    lanes_v = row_lanes(num_tokens, dim)
    lanes_s = row_lanes(num_tokens * num_queries, dim)
    dev = partial_TD.device
    qp = triton.next_power_of_2(num_queries)
    rstd_T = torch.empty(num_tokens, device=dev, dtype=torch.float32)
    score = torch.empty(
        num_tokens, num_queries, states, device=dev, dtype=torch.float32
    )
    block, warps, unroll = _rows_block(lanes_v, lanes_s, "scores", num_queries)
    blocks = _block_args(blocks_TD)
    _scores_kernel[(triton.cdiv(num_tokens, block),)](
        query,
        partial_TD,
        *blocks,
        rstd_T,
        score,
        num_tokens,
        mean_factor(num_tokens, dim),
        eps,
        D=dim,
        Q=num_queries,
        QP=qp,
        NB=num_blocks,
        WV=lanes_v,
        WS=lanes_s,
        BT=block,
        UNROLL=unroll,
        num_warps=warps,
        **_LAUNCH,
    )
    probs = torch.empty_like(score)
    out = torch.empty(num_tokens, num_queries, dim, device=dev, dtype=torch.float32)
    cols = OUTPUT_COLUMNS
    _output_kernel[(num_tokens, triton.cdiv(dim, cols))](
        partial_TD,
        *blocks,
        rstd_T,
        score,
        probs,
        out,
        _fp32(dim**-0.5),
        D=dim,
        Q=num_queries,
        QP=qp,
        NB=num_blocks,
        P=triton.next_power_of_2(states),
        DB=cols,
        num_warps=4,
        **_LAUNCH,
    )
    return out, rstd_T, probs


def backward(grad_TQD, query, partial_TD, *blocks_TD, rstd_T, probs):
    """The query's, the partial block's and each block's gradients."""
    num_tokens, dim, num_queries, num_blocks = _shape(query, partial_TD, blocks_TD)
    states = num_blocks + 1
    lanes_v = row_lanes(num_tokens, dim)
    lanes_s = row_lanes(num_tokens * num_queries, dim)
    grad_TQD = grad_TQD.contiguous()
    qp = triton.next_power_of_2(num_queries)
    scale = _fp32(dim**-0.5)
    grad_score = torch.empty_like(probs)
    grad_partial = torch.empty_like(partial_TD)
    grad_blocks = [torch.empty_like(b) for b in blocks_TD]
    block, warps, unroll = _rows_block(lanes_v, lanes_s, "backward", num_queries)
    _backward_kernel[(triton.cdiv(num_tokens, block),)](
        query,
        partial_TD,
        *_block_args(blocks_TD),
        grad_TQD,
        rstd_T,
        probs,
        grad_score,
        grad_partial,
        *_block_args(grad_blocks),
        num_tokens,
        scale,
        _fp32(np.float32(1.0) / np.float32(dim)),
        D=dim,
        Q=num_queries,
        QP=qp,
        NB=num_blocks,
        P=triton.next_power_of_2(states),
        WV=lanes_v,
        WS=lanes_s,
        BT=block,
        UNROLL=unroll,
        num_warps=warps,
        **_LAUNCH,
    )
    grad_query = _query_grad(query, partial_TD, blocks_TD, rstd_T, grad_score)
    return grad_query, grad_partial, *grad_blocks


def _query_grad(query, partial_TD, blocks_TD, rstd_T, grad_score):
    num_tokens, dim, num_queries, num_blocks = _shape(query, partial_TD, blocks_TD)
    states = num_blocks + 1
    columns = num_queries * dim
    dev = partial_TD.device
    sums = torch.empty(states, columns, device=dev, dtype=torch.float32)
    cols_per_program, col_warps = COLUMN_SUM_BLOCK
    blocks = _block_args(blocks_TD)
    for k, (row0, n) in enumerate(row_pieces(num_tokens, columns, element_size=4)):
        height, ctas, stride = column_sum_config(n, columns, dev)
        part = partials(states, columns, height, ctas, dev)
        grid = (triton.cdiv(columns, cols_per_program), ctas, states)
        _query_grad_partial_kernel[grid](
            partial_TD,
            *blocks,
            rstd_T,
            grad_score,
            part,
            row0,
            n,
            stride,
            part.shape[-1],
            D=dim,
            Q=num_queries,
            NB=num_blocks,
            BH=height,
            CB=cols_per_program,
            num_warps=col_warps,
            **_LAUNCH,
        )
        combine(part, sums, ctas, accumulate=k > 0)
    grad_query = torch.empty_like(query)
    _query_grad_final_kernel[(triton.cdiv(columns, 1024),)](
        sums, grad_query, columns, M=states, CB=1024, num_warps=4, **_LAUNCH
    )
    return grad_query
