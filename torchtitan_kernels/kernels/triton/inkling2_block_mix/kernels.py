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
  Each state's gradient has two contributions, ``g * probs`` (the output's
  multiply) and then ``grad_score * q`` (the score's), each first summed
  over the Q queries for Q = 3 or 4 (ATen's reduction over a strided dim:
  query q into accumulator q of 4 from +0, then chained; more than 4
  queries would add twice into some). The normed partial block's two
  are added; a block snapshot's are written as two tensors, which autograd
  adds in that order to what the snapshot's other uses passed before. The
  normed partial block's gradient then runs the RMSNorm's backward:
  ``grad_rstd = sum(grad_normed * p)`` (a row sum),
  ``grad_var = ((-0.5 * grad_rstd) * ((rstd * rstd) * rstd)) * fl(1 / D)``;
  the partial block's gradient is the multiply's ``grad_normed * rstd`` and
  then the square's ``grad_var * (2 p)``: for an fp32 partial block (which
  native reads in place, no cast) two tensors autograd adds as it adds a
  snapshot's, for a bf16 one their sum, cast to bf16 (native's cast adds them
  in fp32 first).
- The query's gradient: per state, the sum over T of ``grad_score * s`` in
  the order of ATen's reduction over dim 0 of a contiguous fp32
  ``[T, Q * D]`` (``kernels/triton/column_sum_order.py``); then the M sums
  added in the order autograd accumulates them, the last state's first.

The kernels. Forward: one persistent kernel with a few programs per SM, a
token per step: the rstd, then the scores, which read the blocks as one
``[blocks, Q, W, 4]`` tile per chunk (a row per block, so every block's loads
are in flight at once), the softmax, then the output, which reads the token's
states again while they are still in L2. Backward: a persistent kernel, a
token per step, for the probabilities' gradients (the same tile), the softmax
backward and the rstd's gradient; a 2D kernel for every block's and the
partial block's gradient terms; then the query's column sums.

The row sums use ``kernels/triton/row_sum_order.py``'s ``lane_chain`` and
``mean_factor``. That module models 16 rows or more; with fewer, ATen widens a
row to 64 to 512 lanes in one halving tree, which ``row_lanes`` and
``row_sum_order.tree`` model. ``row_lanes``, ``_rsqrt``, ``_chunk`` and
``_pick`` are copies of ``attention_residual``'s
(``kernels/triton/attention_residual/kernels.py``).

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
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, mean_factor, tree

_VEC = 4  # fp32 elements per 16-byte vector in ATen's row sums
_MAX_THREADS = 512  # ATen's reduction block for fp32
MAX_BLOCKS = 8  # block-snapshot pointers a kernel takes
QUERIES = (1, 3, 4)  # the call sites' query counts (at most 4, _state_grad)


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
def _lane_total(acc, BR: tl.constexpr, W: tl.constexpr):
    # acc: [BR, W, 4] per-lane accumulators -> [BR]: ((a0 + a1) + a2) + a3,
    # then the halving tree over the W lanes
    return tree(lane_chain(tl.reshape(acc, [BR, W * 4]), BR, W, 4), BR, W)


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
def _softmax(s, jmask, R: tl.constexpr, P: tl.constexpr):
    # s: [R, P] scores (padded states masked) -> ATen's warp softmax per row
    s = tl.where(jmask[None, :], s, float("-inf"))
    e = libdevice.exp(s - tl.max(s, axis=1)[:, None])
    total = tree(e, R, P)  # from +0: e >= +0
    return tl.math.div_rn(e, total[:, None])


@triton.jit
def _block_ptrs(
    S0, S1, S2, S3, S4, S5, S6, S7, MP: tl.constexpr, ALIGNED: tl.constexpr
):
    # [MP]: block m's pointer in row m. With ALIGNED (every block 16-byte
    # aligned) the hint keeps the loads vectorized through the select.
    m = tl.arange(0, MP)
    p = tl.where(m == 1, S1, S0)
    if MP > 2:
        p = tl.where(m == 2, S2, p)
        p = tl.where(m == 3, S3, p)
    if MP > 4:
        p = tl.where(m == 4, S4, p)
        p = tl.where(m == 5, S5, p)
        p = tl.where(m == 6, S6, p)
        p = tl.where(m == 7, S7, p)
    if ALIGNED:
        p = tl.multiple_of(p, 16)
    return p


@triton.jit
def _variance(PART, row, W: tl.constexpr, D: tl.constexpr, UNROLL: tl.constexpr):
    # the partial block's row of squares summed in ATen's order, [1]
    K: tl.constexpr = (D // 4 + W - 1) // W
    acc = tl.zeros([W, 4], tl.float32)
    for k in tl.range(K, loop_unroll_factor=UNROLL):
        c, cmask = _chunk(k, W, D)
        x = tl.load(PART + row + c, mask=cmask, other=0.0).to(tl.float32)
        acc += x * x
    return _lane_total(acc[None], 1, W)


@triton.jit
def _forward_kernel(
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
    PROBS,
    OUT,
    T,
    factor,
    eps,
    scale,
    D: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NB: tl.constexpr,
    MP: tl.constexpr,
    P: tl.constexpr,
    WV: tl.constexpr,
    WS: tl.constexpr,
    DB: tl.constexpr,
    UNROLL: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    # A persistent loop over tokens; per token: the partial block's rstd (a
    # row sum over T rows, WV lanes), every state's score for each query (row
    # sums over T * Q rows, WS lanes: a [MP, QP, WS, 4] tile of the blocks,
    # one row per block, and the normed partial block), the softmax, then
    # out = ((probs_0 * s_0) + probs_1 * s_1) + ..., which reads the token's
    # states again while they are in L2.
    M: tl.constexpr = NB + 1
    m = tl.arange(0, MP)
    mmask = m < NB
    qi = tl.arange(0, QP)
    qmask = qi < Q
    j = tl.arange(0, P)
    jmask = j < M
    KS: tl.constexpr = (D // 4 + WS - 1) // WS
    bptrs = _block_ptrs(S0, S1, S2, S3, S4, S5, S6, S7, MP, ALIGNED)
    for t in tl.range(tl.program_id(0), T, tl.num_programs(0)):
        t64 = t.to(tl.int64)
        row = t64 * D
        rstd = _rsqrt(_variance(PART, row, WV, D, UNROLL) * factor + eps)
        # every tile is loaded at its final rank: [MP, QP, WS, 4], with size-1
        # dims to broadcast, so no product changes the layout
        accb = tl.zeros([MP, QP, WS, 4], tl.float32)
        accp = tl.zeros([1, QP, WS, 4], tl.float32)
        q4 = qi[None, :, None, None]
        for k in tl.range(KS, loop_unroll_factor=UNROLL):
            c, cmask = _chunk(k, WS, D)
            c4 = c[None, None]
            cmask4 = cmask[None, None]
            qv = tl.load(QUERY + q4 * D + c4, mask=(q4 < Q) & cmask4, other=0.0)
            bmask = mmask[:, None, None, None] & cmask4
            xb = tl.load(bptrs[:, None, None, None] + row + c4, mask=bmask, other=0.0)
            accb += xb * qv
            xp = tl.load(PART + row + c4, mask=cmask4, other=0.0).to(tl.float32)
            accp += (xp * rstd) * qv
        sb = tl.reshape(
            _lane_total(tl.reshape(accb, [MP * QP, WS, 4]), MP * QP, WS), [MP, QP]
        )
        sp = _lane_total(tl.reshape(accp, [QP, WS, 4]), QP, WS)
        scores = tl.zeros([QP, P], tl.float32)
        for b in tl.static_range(NB):
            sel = (j == b)[None, :]
            scores = tl.where(sel, _pick(sb, (m == b)[:, None], 0)[:, None], scores)
        scores = tl.where((j == NB)[None, :], sp[:, None], scores)
        probs = _softmax(scores * scale, jmask, QP, P)
        tq = t64 * Q + qi
        pmask = qmask[:, None] & jmask[None, :]
        tl.store(PROBS + tq[:, None] * M + j[None, :], probs, mask=pmask)
        tl.store(RSTD + t64 + tl.arange(0, 1), rstd)
        # the stores above, visible to every thread of the program
        tl.debug_barrier()
        tq2 = tq[:, None]
        qmask2 = qmask[:, None]
        for c0 in tl.range(0, D, DB):
            cols = c0 + tl.arange(0, DB)[None, :]
            cmask = cols < D
            out = tl.zeros([QP, DB], tl.float32)
            for b in tl.static_range(M):
                if b == NB:
                    x = tl.load(PART + row + cols, mask=cmask, other=0.0)
                    x = x.to(tl.float32) * rstd
                else:
                    ptr = _block(S0, S1, S2, S3, S4, S5, S6, S7, b) + row + cols
                    x = tl.load(ptr, mask=cmask, other=0.0)
                prob = tl.load(PROBS + tq2 * M + b, mask=qmask2, other=0.0)
                y = prob * x
                if b == 0:
                    out = y
                else:
                    out = out + y
            tl.store(OUT + tq2 * D + cols, out, mask=qmask2 & cmask)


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
    # State b's two gradient terms at the columns c, each [BT, W, 4]: g *
    # probs and grad_score * q, each summed over the queries as native's
    # sum_to does. For Q = 1 there is no sum; otherwise ATen's reduction over
    # a strided dim (query q into accumulator q of 4, from +0, then chained;
    # Q <= 4) adds the queries in turn from +0.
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
    return grad_mix, grad_scores


@triton.jit
def _grad_scores_kernel(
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
    GVAR,
    T,
    scale,
    inv_d,
    D: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NB: tl.constexpr,
    MP: tl.constexpr,
    P: tl.constexpr,
    WV: tl.constexpr,
    WS: tl.constexpr,
    UNROLL: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    # A persistent loop over tokens; per token: every state's probability
    # gradient for each query (row sums over T * Q rows, WS lanes: a [MP, QP,
    # WS, 4] tile of the blocks, one row per block, and the normed partial
    # block); the softmax backward; then the rstd's gradient (a row sum over
    # T rows, WV lanes) and grad_var.
    M: tl.constexpr = NB + 1
    m = tl.arange(0, MP)
    mmask = m < NB
    qi = tl.arange(0, QP)
    qmask = qi < Q
    j = tl.arange(0, P)
    jmask = j < M
    KV: tl.constexpr = (D // 4 + WV - 1) // WV
    KS: tl.constexpr = (D // 4 + WS - 1) // WS
    bptrs = _block_ptrs(S0, S1, S2, S3, S4, S5, S6, S7, MP, ALIGNED)
    for t in tl.range(tl.program_id(0), T, tl.num_programs(0)):
        t64 = t.to(tl.int64)
        row = t64 * D
        tq = t64 * Q + qi
        rstd = tl.load(RSTD + t64 + tl.arange(0, 1))
        # every tile is loaded at its final rank (see _forward_kernel)
        accb = tl.zeros([MP, QP, WS, 4], tl.float32)
        accp = tl.zeros([1, QP, WS, 4], tl.float32)
        grow = (tq * D)[None, :, None, None]
        q4 = qi[None, :, None, None]
        for k in tl.range(KS, loop_unroll_factor=UNROLL):
            c, cmask = _chunk(k, WS, D)
            c4 = c[None, None]
            cmask4 = cmask[None, None]
            g = tl.load(GRAD + grow + c4, mask=(q4 < Q) & cmask4, other=0.0)
            bmask = mmask[:, None, None, None] & cmask4
            xb = tl.load(bptrs[:, None, None, None] + row + c4, mask=bmask, other=0.0)
            accb += xb * g
            xp = tl.load(PART + row + c4, mask=cmask4, other=0.0).to(tl.float32)
            accp += (xp * rstd) * g
        sb = tl.reshape(
            _lane_total(tl.reshape(accb, [MP * QP, WS, 4]), MP * QP, WS), [MP, QP]
        )
        sp = _lane_total(tl.reshape(accp, [QP, WS, 4]), QP, WS)
        grad_probs = tl.zeros([QP, P], tl.float32)
        for b in tl.static_range(NB):
            sel = (j == b)[None, :]
            grad_probs = tl.where(
                sel, _pick(sb, (m == b)[:, None], 0)[:, None], grad_probs
            )
        grad_probs = tl.where((j == NB)[None, :], sp[:, None], grad_probs)
        # ATen's softmax backward over each query's states
        pmask = qmask[:, None] & jmask[None, :]
        poffs = tq[:, None] * M + j[None, :]
        probs = tl.load(PROBS + poffs, mask=pmask, other=0.0)
        tmp = grad_probs * probs
        # each lane adds its value to +0 first
        total = tree(tmp + 0.0, QP, P)
        # nvcc's fma(-probs, sum, tmp); a multiply negates zeros too (Triton's
        # unary minus is 0 - x)
        grad_score = tl.fma(probs * -1.0, total[:, None], tmp) * scale
        tl.store(GSCORE + poffs, grad_score, mask=pmask)
        # the stores above, visible to every thread of the program
        tl.debug_barrier()
        tok64 = t64 + tl.arange(0, 1)
        tmask = tok64 < T
        acc = tl.zeros([1, WV, 4], tl.float32)
        for k in tl.range(KV, loop_unroll_factor=UNROLL):
            c, cmask = _chunk(k, WV, D)
            grad_mix, grad_scores = _state_grad(
                GRAD, QUERY, PROBS, GSCORE, tok64, tmask, c, cmask, NB, D, Q, M, 1, WV
            )
            grad_normed = grad_mix + grad_scores
            x = tl.load(PART + row + c[None], mask=cmask[None], other=0.0)
            acc += grad_normed * x.to(tl.float32)
        grad_rstd = _lane_total(acc, 1, WV)
        grad_var = ((grad_rstd * -0.5) * ((rstd * rstd) * rstd)) * inv_d
        tl.store(GVAR + t64 + tl.arange(0, 1), grad_var)


@triton.jit
def _grad_states_kernel(
    QUERY,
    PART,
    GRAD,
    RSTD,
    PROBS,
    GSCORE,
    GVAR,
    GPART,
    GPART_SQUARE,
    GM0,
    GM1,
    GM2,
    GM3,
    GM4,
    GM5,
    GM6,
    GM7,
    GS0,
    GS1,
    GS2,
    GS3,
    GS4,
    GS5,
    GS6,
    GS7,
    T,
    D: tl.constexpr,
    Q: tl.constexpr,
    NB: tl.constexpr,
    BT: tl.constexpr,
    DB: tl.constexpr,
    SPLIT_PARTIAL: tl.constexpr,
):
    # Tokens [BT * pid0, BT * (pid0 + 1)), columns [DB * pid1, DB * (pid1 +
    # 1)): each block's two gradient terms (GM*: the output's multiply, GS*:
    # the score's), then the partial block's, grad_normed * rstd and
    # grad_var * (2 p): to GPART and GPART_SQUARE with SPLIT_PARTIAL (an fp32
    # partial block), else added into GPART in its dtype.
    M: tl.constexpr = NB + 1
    tok = tl.program_id(0) * BT + tl.arange(0, BT)
    tmask = tok < T
    tok64 = tok.to(tl.int64)
    row = (tok64 * D)[:, None, None]
    c = tl.program_id(1) * DB + tl.arange(0, DB // 4)[:, None] * 4 + tl.arange(0, 4)
    cmask = c < D
    mask = tmask[:, None, None] & cmask[None]
    for b in tl.static_range(M):
        grad_mix, grad_scores = _state_grad(
            GRAD, QUERY, PROBS, GSCORE, tok64, tmask, c, cmask, b, D, Q, M, BT, DB // 4
        )
        if b == NB:
            grad_normed = grad_mix + grad_scores
            x = tl.load(PART + row + c[None], mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD + tok, mask=tmask, other=0.0)[:, None, None]
            grad_var = tl.load(GVAR + tok, mask=tmask, other=0.0)[:, None, None]
            grad_p_mul = grad_normed * rstd
            grad_p_square = grad_var * (x * 2.0)
            if SPLIT_PARTIAL:
                tl.store(GPART + row + c[None], grad_p_mul, mask=mask)
                tl.store(GPART_SQUARE + row + c[None], grad_p_square, mask=mask)
            else:
                grad_p = grad_p_mul + grad_p_square
                tl.store(
                    GPART + row + c[None],
                    grad_p.to(GPART.dtype.element_ty),
                    mask=mask,
                )
        else:
            offs = row + c[None]
            tl.store(
                _block(GM0, GM1, GM2, GM3, GM4, GM5, GM6, GM7, b) + offs,
                grad_mix,
                mask=mask,
            )
            tl.store(
                _block(GS0, GS1, GS2, GS3, GS4, GS5, GS6, GS7, b) + offs,
                grad_scores,
                mask=mask,
            )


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
    part_strides,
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
    sums = b.to(tl.int64) * part_strides[0]
    store_partials(
        PARTIALS + sums, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB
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
# (warps, loop unroll, programs per SM) of the probabilities' gradients;
# free: ATen's order fixes only what each lane adds in turn
GRAD_SCORES_BLOCK = (8, 4, 16)
# (tokens, columns, warps) per program of the states' gradients; free: they
# are elementwise
GRAD_STATES_BLOCK = (2, 1024, 4)
# (warps, loop unroll, programs per SM, output columns per step) of the
# forward, by query count and partial block dtype (tuned at 4k to 64k tokens,
# 8 blocks; Q = 4 at 1 block, D = 2304, as 2-mini's message mixes); free:
# ATen's order fixes only what each lane adds in turn. Few programs per SM
# keep a token's states in L2 until its output reads them.
FORWARD_BLOCK = {
    (1, torch.float32): (8, 4, 4, 4096),
    (1, torch.bfloat16): (8, 8, 16, 1024),
    (3, torch.float32): (4, 4, 16, 1024),
    (3, torch.bfloat16): (4, 4, 16, 1024),
    (4, torch.float32): (4, 1, 32, 512),
    (4, torch.bfloat16): (4, 1, 32, 512),
}
# (columns per program, warps) of the query gradient's column sums; free:
# ATen's order fixes only which rows each accumulator adds
COLUMN_SUM_BLOCK = (128, 4)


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


def _aligned(blocks_TD) -> bool:
    return all(b.data_ptr() % 16 == 0 for b in blocks_TD)


def _block_args(blocks_TD):
    # MAX_BLOCKS pointers of one type; the kernels never read the unused ones
    return [*blocks_TD, *[blocks_TD[0]] * (MAX_BLOCKS - len(blocks_TD))]


def _num_sms(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def forward(query, partial_TD, *blocks_TD, eps):
    """``out_TQD``, then ``rstd_T`` and ``probs_TQM`` (fp32) for the
    backward."""
    num_tokens, dim, num_queries, num_blocks = _shape(query, partial_TD, blocks_TD)
    states = num_blocks + 1
    lanes_v = row_lanes(num_tokens, dim)
    lanes_s = row_lanes(num_tokens * num_queries, dim)
    dev = partial_TD.device
    rstd_T = torch.empty(num_tokens, device=dev, dtype=torch.float32)
    probs = torch.empty(
        num_tokens, num_queries, states, device=dev, dtype=torch.float32
    )
    out = torch.empty(num_tokens, num_queries, dim, device=dev, dtype=torch.float32)
    warps, unroll, per_sm, cols = FORWARD_BLOCK[num_queries, partial_TD.dtype]
    _forward_kernel[(min(num_tokens, per_sm * _num_sms(dev)),)](
        query,
        partial_TD,
        *_block_args(blocks_TD),
        rstd_T,
        probs,
        out,
        num_tokens,
        mean_factor(num_tokens, dim),
        eps,
        _fp32(dim**-0.5),
        D=dim,
        Q=num_queries,
        QP=triton.next_power_of_2(num_queries),
        NB=num_blocks,
        MP=max(2, triton.next_power_of_2(num_blocks)),
        P=triton.next_power_of_2(states),
        WV=lanes_v,
        WS=lanes_s,
        DB=cols,
        UNROLL=unroll,
        ALIGNED=_aligned(blocks_TD),
        num_warps=warps,
        **_LAUNCH,
    )
    return out, rstd_T, probs


def backward(grad_TQD, query, partial_TD, *blocks_TD, rstd_T, probs):
    """The query's gradient; the partial block's, as two terms for an fp32
    partial block (the multiply's, then the square's), else one; then each
    block's two terms (the output's multiply's, then the score's)."""
    num_tokens, dim, num_queries, num_blocks = _shape(query, partial_TD, blocks_TD)
    states = num_blocks + 1
    lanes_v = row_lanes(num_tokens, dim)
    lanes_s = row_lanes(num_tokens * num_queries, dim)
    dev = partial_TD.device
    grad_TQD = grad_TQD.contiguous()
    grad_score = torch.empty_like(probs)
    grad_var = torch.empty_like(rstd_T)
    warps, unroll, per_sm = GRAD_SCORES_BLOCK
    _grad_scores_kernel[(min(num_tokens, per_sm * _num_sms(dev)),)](
        query,
        partial_TD,
        *_block_args(blocks_TD),
        grad_TQD,
        rstd_T,
        probs,
        grad_score,
        grad_var,
        num_tokens,
        _fp32(dim**-0.5),
        _fp32(np.float32(1.0) / np.float32(dim)),
        D=dim,
        Q=num_queries,
        QP=triton.next_power_of_2(num_queries),
        NB=num_blocks,
        MP=max(2, triton.next_power_of_2(num_blocks)),
        P=triton.next_power_of_2(states),
        WV=lanes_v,
        WS=lanes_s,
        UNROLL=unroll,
        ALIGNED=_aligned(blocks_TD),
        num_warps=warps,
        **_LAUNCH,
    )
    split_partial = partial_TD.dtype == torch.float32
    grad_partial = [torch.empty_like(partial_TD) for _ in range(1 + split_partial)]
    grad_mix = [torch.empty_like(b) for b in blocks_TD]
    grad_scores = [torch.empty_like(b) for b in blocks_TD]
    block, cols, warps = GRAD_STATES_BLOCK
    _grad_states_kernel[(triton.cdiv(num_tokens, block), triton.cdiv(dim, cols))](
        query,
        partial_TD,
        grad_TQD,
        rstd_T,
        probs,
        grad_score,
        grad_var,
        grad_partial[0],
        grad_partial[-1],
        *_block_args(grad_mix),
        *_block_args(grad_scores),
        num_tokens,
        D=dim,
        Q=num_queries,
        NB=num_blocks,
        BT=block,
        DB=cols,
        SPLIT_PARTIAL=split_partial,
        num_warps=warps,
        **_LAUNCH,
    )
    grad_query = _query_grad(query, partial_TD, blocks_TD, rstd_T, grad_score)
    grad_blocks = [g for pair in zip(grad_mix, grad_scores) for g in pair]
    return grad_query, *grad_partial, *grad_blocks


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
            part.stride(),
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
