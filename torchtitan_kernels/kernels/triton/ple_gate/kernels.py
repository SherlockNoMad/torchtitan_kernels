# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``ple_gate`` that match its native reference bit for bit
on the validated environment below.

Native (eager) applies three grouped offset RMSNorms (``rms_norm`` over each
group of D channels in fp32 with torch's native CuTe-DSL kernel (torch._native),
times ``1 + weight``, cast to bf16): to the key and to x, then to the gated
value. Between them, each (token, stream) gets a score from
``(key * query).sum(-1)`` (bf16 product, ATen's row reduction) and a few bf16
elementwise ops on the [T, S] scores, and ``gated = sigmoid(score) * value``.
Its backward sums the gate's gradient products over D (for the score) and over
S (for the value), and each weight's fp32 gradient product over T, with ATen
reductions.

Forward is one kernel; backward is two (the third norm's input gradient with
the gate's gradients; the score's gradient into the first two norms' input
gradients) plus the weight gradients' column sums. Every reduction runs in
the order of the native kernel that does it:

- The norms (T * S rows of D) in the norm's order
  (``kernels/triton/rmsnorm_order.py``, 4 fp32 per vector): fma chains over
  (x, x) forward and (x * rstd, grad_normed) backward; forward
  ``rstd = rsqrt.approx.ftz(div.rn(s, D) + eps)``; backward
  ``mean = div.rn(s, D)`` and
  ``grad_x = fma(-(x * rstd), mean, grad_normed) * rstd`` (the norm folds that
  multiply into the subtraction when it has no weight).
- ATen's sums of bf16 products over D (the score, and the gate's gradient for
  it; fp32, cast to bf16): ``W`` lanes per row, each loading 8-element vectors
  w, w + W, ..., with W = 32 from 16 rows on and more for fewer rows
  (``_row_sum_lanes``). Per lane, element i of each vector adds into
  accumulator i in order; the 8 accumulators add in order; the lanes combine
  by a halving tree.
- ATen's sum over S (the gate's gradient for the value): one thread per
  output adds the S products in order.
- The weight gradients add their fp32 products over T in the order of ATen's
  reduction over dim 0 of a contiguous ``[T, C]``
  (``kernels/triton/column_sum_order.py``). They recompute each product
  instead of storing it.

The [T, S] score ops round to bf16 after each op as native's do, with
``sqrt.rn``, ``div.rn`` and libdevice's ``expf``; their backward follows eager
autograd's formulas op by op.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. These orders belong to
torch's native kernels and the compiler they are built with, to ATen's
reductions and to the GPU's SM count; other torch builds, cutlass-dsl versions
or GPUs can change them.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
    split8,
)

_VEC = 4  # fp32 elements per 16-byte vector
_MAX_THREADS = 512  # ATen's reduction block size limit


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def _row_sum_lanes(rows: int, d: int) -> int:
    """The lanes per row of ATen's sum over the last dim of a contiguous bf16
    ``[rows, d]`` (setReduceConfig with 8-element vectors)."""
    dim0 = d // 8
    d0p = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1p = _last_pow2(rows) if rows < _MAX_THREADS else _MAX_THREADS
    width = min(d0p, 32)
    height = min(d1p, _MAX_THREADS // width)
    return min(d0p, _MAX_THREADS // height)


@triton.jit
def _bf16(x):
    # round to bf16, as each of native's bf16 ops does
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _lane_tree(s, BM: tl.constexpr, N: tl.constexpr):
    # [BM, N] -> [BM]: lane i adds lane i + N / 2, then i + N / 4, .. (ATen's
    # shared-memory steps, then its warp shuffles)
    if N >= 512:
        s = tl.sum(tl.reshape(s, [BM, 2, 256]), axis=1)
    if N >= 256:
        s = tl.sum(tl.reshape(s, [BM, 2, 128]), axis=1)
    if N >= 128:
        s = tl.sum(tl.reshape(s, [BM, 2, 64]), axis=1)
    if N >= 64:
        s = tl.sum(tl.reshape(s, [BM, 2, 32]), axis=1)
    if N >= 32:
        s = tl.sum(tl.reshape(s, [BM, 2, 16]), axis=1)
    if N >= 16:
        s = tl.sum(tl.reshape(s, [BM, 2, 8]), axis=1)
    if N >= 8:
        s = tl.sum(tl.reshape(s, [BM, 2, 4]), axis=1)
    if N >= 4:
        s = tl.sum(tl.reshape(s, [BM, 2, 2]), axis=1)
    if N >= 2:
        s = tl.sum(tl.reshape(s, [BM, 2, 1]), axis=1)
    return tl.reshape(s, [BM])


@triton.jit
def _aten_row_sum(a0, a1, a2, a3, a4, a5, a6, a7, BM: tl.constexpr, W: tl.constexpr):
    # ATen's last steps of a sum over D: each lane's 8 accumulators in order,
    # then a halving tree over the lanes
    s = ((((((a0 + a1) + a2) + a3) + a4) + a5) + a6) + a7
    return _lane_tree(s, BM, W)


@triton.jit
def _rstd(s, eps, BM: tl.constexpr, L: tl.constexpr, D: tl.constexpr):
    return rsqrt_approx_ftz(
        tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], D, tl.float32)) + eps
    )


@triton.jit
def _mean(s, BM: tl.constexpr, L: tl.constexpr, D: tl.constexpr):
    return tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], D, tl.float32))[
        :, None, None
    ]


@triton.jit
def _offset(W, wcol, mask):
    # 1 + weight.float()
    return tl.load(W + wcol, mask=mask, other=0.0).to(tl.float32) + 1.0


@triton.jit
def _score_ops(score_sum, scale):
    # native's [T, S] ops after the sum: scale, abs, clamp_min(1e-6), sqrt,
    # times sign, sigmoid, each rounded to bf16
    scaled = _bf16(score_sum * scale)
    magnitude = tl.abs(scaled)
    root = _bf16(tl.sqrt_rn(_bf16(tl.where(magnitude < 1e-6, 1e-6, magnitude))))
    sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
    score = _bf16(root * sign)
    sig = _bf16(tl.math.div_rn(1.0, 1.0 + libdevice.exp(-score)))
    return magnitude, root, sign, sig


@triton.jit
def _score_ops_backward(grad_sig, score_sum, scale):
    # the score ops' gradients, as eager autograd computes them, op by op
    magnitude, root, sign, sig = _score_ops(score_sum, scale)
    grad_score = _bf16((grad_sig * (1.0 - sig)) * sig)  # sigmoid
    grad_root = _bf16(grad_score * sign)  # times sign
    grad_clamped = _bf16(tl.math.div_rn(grad_root, _bf16(2.0 * root)))  # sqrt
    grad_abs = tl.where(magnitude >= 1e-6, grad_clamped, 0.0)  # clamp_min
    grad_scaled = _bf16(grad_abs * sign) + 0.0  # abs, plus sign's zeros
    return _bf16(grad_scaled * scale)  # the scale


@triton.jit
def _prefetch_l1(ptrs):
    # ask L1 for the 128-byte line at each pointer (no data, no fault); the
    # output is a dummy (early-clobber, as every multi-step asm block's)
    return tl.inline_asm_elementwise(
        "prefetch.global.L1 [$1];\n\tmov.u32 $0, 0;",
        "=&r,l",
        [ptrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _forward_kernel(
    KEY,
    X,
    VALUE,
    WK,
    WQ,
    WC,
    GATED,
    OUT,
    SCORE_SUM,
    RSTD_K,
    RSTD_Q,
    RSTD_C,
    eps,
    scale,
    R,
    S: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    J: tl.constexpr,
    BM: tl.constexpr,
    UNROLL: tl.constexpr,
    KEEP: tl.constexpr,
    DROP: tl.constexpr,
    STAGED: tl.constexpr,
):
    # rows r = t * S + s: the key and query norms of the group, their score,
    # the gate and the third norm
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < R
    base = rows[:, None, None] * D
    vbase = ((rows // S) * D)[:, None, None]
    wbase = ((rows % S) * D)[:, None, None]
    lane = tl.arange(0, L)
    e = tl.arange(0, 4)
    if STAGED:
        # Few rows per SM: each row's passes wait on their loads, and the
        # last two passes' loads can't move above the stores before them
        # (they may alias). So: every line of the row's key, x, value and
        # weights into L1 first (D <= 3072: at most 48 lines each), then all
        # of its value and conv weight loads, held in registers until gated
        # and out are stored in one pass at the end.
        prow = tl.minimum(rows, R - 1)
        lines = tl.minimum(tl.arange(0, 64) * 64, D - 64)[None, :]
        _prefetch_l1(KEY + (prow * D)[:, None] + lines)
        _prefetch_l1(X + (prow * D)[:, None] + lines)
        _prefetch_l1(VALUE + ((prow // S) * D)[:, None] + lines)
        _prefetch_l1(WK + ((prow % S) * D)[:, None] + lines)
        _prefetch_l1(WQ + ((prow % S) * D)[:, None] + lines)
        _prefetch_l1(WC + ((prow % S) * D)[:, None] + lines)
        values = ()
        conv_weights = ()
        for k in tl.static_range(K):
            vcol = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
            vmask = row_mask[:, None, None] & (vcol < D)
            values = values + (tl.load(VALUE + vbase + vcol, mask=vmask, other=0.0),)
            conv_weights = conv_weights + (
                tl.load(WC + wbase + vcol, mask=vmask, other=0.0),
            )
    sk = tl.zeros([BM, L], tl.float32)
    sq = tl.zeros([BM, L], tl.float32)
    for k in tl.range(K, loop_unroll_factor=UNROLL):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        kx = tl.load(KEY + base + col, mask=mask, other=0.0, eviction_policy=KEEP).to(
            tl.float32
        )
        qx = tl.load(X + base + col, mask=mask, other=0.0, eviction_policy=KEEP).to(
            tl.float32
        )
        sk = fma_chain(kx, kx, sk, BM, L, 4)
        sq = fma_chain(qx, qx, sq, BM, L, 4)
    rk = _rstd(sk, eps, BM, L, D)[:, None, None]
    rq = _rstd(sq, eps, BM, L, D)[:, None, None]
    tl.store(RSTD_K + rows[:, None, None], rk, mask=row_mask[:, None, None])
    tl.store(RSTD_Q + rows[:, None, None], rq, mask=row_mask[:, None, None])
    # the score: the bf16 product of the normed key and query, summed over D
    wlane = tl.arange(0, W)
    e8 = tl.arange(0, 8)
    a0 = tl.zeros([BM, W], tl.float32)
    a1 = tl.zeros([BM, W], tl.float32)
    a2 = tl.zeros([BM, W], tl.float32)
    a3 = tl.zeros([BM, W], tl.float32)
    a4 = tl.zeros([BM, W], tl.float32)
    a5 = tl.zeros([BM, W], tl.float32)
    a6 = tl.zeros([BM, W], tl.float32)
    a7 = tl.zeros([BM, W], tl.float32)
    # staged: the loop in two unrolled halves
    for j in tl.range(J, loop_unroll_factor=(J + 1) // 2 if STAGED else UNROLL):
        col = (j * W + wlane)[None, :, None] * 8 + e8[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        kx = tl.load(KEY + base + col, mask=mask, other=0.0, eviction_policy=DROP).to(
            tl.float32
        )
        qx = tl.load(X + base + col, mask=mask, other=0.0, eviction_policy=DROP).to(
            tl.float32
        )
        kn = _bf16((kx * rk) * _offset(WK, wbase + col, mask))
        qn = _bf16((qx * rq) * _offset(WQ, wbase + col, mask))
        e0, e1, e2, e3, e4, e5, e6, e7 = split8(_bf16(kn * qn), BM, W)
        a0 += e0
        a1 += e1
        a2 += e2
        a3 += e3
        a4 += e4
        a5 += e5
        a6 += e6
        a7 += e7
    score_sum = _bf16(_aten_row_sum(a0, a1, a2, a3, a4, a5, a6, a7, BM, W))
    tl.store(SCORE_SUM + rows, score_sum.to(tl.bfloat16), mask=row_mask)
    _, _, _, sig = _score_ops(score_sum, scale)
    sig = sig[:, None, None]
    # gated = bf16(sigmoid(score) * value) and its norm
    s = tl.zeros([BM, L], tl.float32)
    if STAGED:
        for k in tl.static_range(K):
            gated = _bf16(sig * values[k].to(tl.float32))
            s = fma_chain(gated, gated, s, BM, L, 4)
        rc = _rstd(s, eps, BM, L, D)[:, None, None]
        tl.store(RSTD_C + rows[:, None, None], rc, mask=row_mask[:, None, None])
        for k in tl.static_range(K):
            col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
            mask = row_mask[:, None, None] & (col < D)
            gated = _bf16(sig * values[k].to(tl.float32))
            tl.store(
                GATED + base + col,
                gated.to(GATED.dtype.element_ty),
                mask=mask,
                eviction_policy=DROP,
            )
            out = (gated * rc) * (conv_weights[k].to(tl.float32) + 1.0)
            tl.store(
                OUT + base + col,
                out.to(OUT.dtype.element_ty),
                mask=mask,
                eviction_policy=DROP,
            )
    else:
        for k in tl.range(K, loop_unroll_factor=UNROLL):
            col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
            mask = row_mask[:, None, None] & (col < D)
            v = tl.load(VALUE + vbase + col, mask=mask, other=0.0).to(tl.float32)
            gated = _bf16(sig * v)
            tl.store(
                GATED + base + col,
                gated.to(GATED.dtype.element_ty),
                mask=mask,
                eviction_policy=DROP,
            )
            s = fma_chain(gated, gated, s, BM, L, 4)
        rc = _rstd(s, eps, BM, L, D)[:, None, None]
        tl.store(RSTD_C + rows[:, None, None], rc, mask=row_mask[:, None, None])
        for k in tl.range(K, loop_unroll_factor=UNROLL):
            col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
            mask = row_mask[:, None, None] & (col < D)
            v = tl.load(VALUE + vbase + col, mask=mask, other=0.0).to(tl.float32)
            out = (_bf16(sig * v) * rc) * _offset(WC, wbase + col, mask)
            tl.store(
                OUT + base + col,
                out.to(OUT.dtype.element_ty),
                mask=mask,
                eviction_policy=DROP,
            )


@triton.jit
def _gate_backward_kernel(
    G_GATED,
    G_OUT,
    SCORE_SUM,
    VALUE,
    WC,
    RSTD_C,
    GRAD_SCORE_SUM,
    GRAD_VALUE,
    T,
    scale,
    S: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    J: tl.constexpr,
    BT: tl.constexpr,
):
    # Per token, for each stream s: total_s, the third norm's input gradient
    # plus gated's own gradient; the score's gradient from the sum over D of
    # bf16(total_s * value); and the value's gradient, the sum over the
    # streams of bf16(total_s * sig_s). S <= 4.
    tokens = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    token_mask = tokens < T
    vbase = (tokens * D)[:, None, None]
    lane = tl.arange(0, L)
    e = tl.arange(0, 4)
    zero = tl.zeros([BT], tl.float32)
    sig = (zero, zero, zero, zero)
    rc = (zero, zero, zero, zero)
    mean = (zero, zero, zero, zero)
    for s in tl.static_range(S):
        rows = tokens * S + s
        score_sum = tl.load(SCORE_SUM + rows, mask=token_mask, other=0.0)
        _, _, _, sig_s = _score_ops(score_sum.to(tl.float32), scale)
        rc_s = tl.load(RSTD_C + rows, mask=token_mask, other=0.0)
        acc = tl.zeros([BT, L], tl.float32)
        for k in range(K):
            col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
            mask = token_mask[:, None, None] & (col < D)
            v = tl.load(VALUE + vbase + col, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(G_OUT + (rows * D)[:, None, None] + col, mask=mask, other=0.0)
            gn = g.to(tl.float32) * _offset(WC, s * D + col, mask)
            xh = _bf16(sig_s[:, None, None] * v) * rc_s[:, None, None]
            acc = fma_chain(xh, gn, acc, BT, L, 4)
        mean_s = tl.reshape(_mean(acc, BT, L, D), [BT])
        sig = sig[:s] + (sig_s,) + sig[s + 1 :]
        rc = rc[:s] + (rc_s,) + rc[s + 1 :]
        mean = mean[:s] + (mean_s,) + mean[s + 1 :]
    wlane = tl.arange(0, W)
    e8 = tl.arange(0, 8)
    z = tl.zeros([BT, W], tl.float32)
    acc8 = ((z,) * 8,) * 4
    for j in range(J):
        col = (j * W + wlane)[None, :, None] * 8 + e8[None, None, :]
        mask = token_mask[:, None, None] & (col < D)
        v = tl.load(VALUE + vbase + col, mask=mask, other=0.0).to(tl.float32)
        grad_value = tl.zeros([BT, W, 8], tl.float32)
        new_acc8 = ()
        for s in tl.static_range(S):
            offs = ((tokens * S + s) * D)[:, None, None] + col
            sig3 = sig[s][:, None, None]
            rc3 = rc[s][:, None, None]
            g = tl.load(G_OUT + offs, mask=mask, other=0.0).to(tl.float32)
            gn = g * _offset(WC, s * D + col, mask)
            xh = _bf16(sig3 * v) * rc3
            dx = _bf16(tl.fma(-xh, mean[s][:, None, None], gn) * rc3)
            gg = tl.load(G_GATED + offs, mask=mask, other=0.0).to(tl.float32)
            total = _bf16(gg + dx)  # autograd's sum of gated's two gradients
            p0, p1, p2, p3, p4, p5, p6, p7 = split8(_bf16(total * v), BT, W)
            a0, a1, a2, a3, a4, a5, a6, a7 = acc8[s]
            new_acc8 = new_acc8 + (
                (
                    a0 + p0,
                    a1 + p1,
                    a2 + p2,
                    a3 + p3,
                    a4 + p4,
                    a5 + p5,
                    a6 + p6,
                    a7 + p7,
                ),
            )
            grad_value = grad_value + _bf16(total * sig3)  # in order over s
        for s in tl.static_range(S, 4):
            new_acc8 = new_acc8 + (acc8[s],)
        acc8 = new_acc8
        tl.store(
            GRAD_VALUE + vbase + col,
            grad_value.to(GRAD_VALUE.dtype.element_ty),
            mask=mask,
        )
    for s in tl.static_range(S):
        a0, a1, a2, a3, a4, a5, a6, a7 = acc8[s]
        grad_sig = _bf16(_aten_row_sum(a0, a1, a2, a3, a4, a5, a6, a7, BT, W))
        rows = tokens * S + s
        score_sum = tl.load(SCORE_SUM + rows, mask=token_mask, other=0.0)
        grad_score_sum = _score_ops_backward(grad_sig, score_sum.to(tl.float32), scale)
        tl.store(GRAD_SCORE_SUM + rows, grad_score_sum.to(tl.bfloat16), mask=token_mask)


@triton.jit
def _scores_backward_kernel(
    GRAD_SCORE_SUM,
    KEY,
    X,
    WK,
    WQ,
    RSTD_K,
    RSTD_Q,
    GRAD_KEY,
    GRAD_X,
    R,
    S: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
):
    # the score sum's gradient into the key and query norms' input gradients
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < R
    base = rows[:, None, None] * D
    wbase = ((rows % S) * D)[:, None, None]
    gsc = tl.load(GRAD_SCORE_SUM + rows, mask=row_mask, other=0.0).to(tl.float32)[
        :, None, None
    ]
    rk = tl.load(RSTD_K + rows, mask=row_mask, other=0.0)[:, None, None]
    rq = tl.load(RSTD_Q + rows, mask=row_mask, other=0.0)[:, None, None]
    lane = tl.arange(0, L)
    e = tl.arange(0, 4)
    sk = tl.zeros([BM, L], tl.float32)
    sq = tl.zeros([BM, L], tl.float32)
    for k in range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        xhk = tl.load(KEY + base + col, mask=mask, other=0.0).to(tl.float32) * rk
        xhq = tl.load(X + base + col, mask=mask, other=0.0).to(tl.float32) * rq
        wk1 = _offset(WK, wbase + col, mask)
        wq1 = _offset(WQ, wbase + col, mask)
        sk = fma_chain(xhk, _bf16(gsc * _bf16(xhq * wq1)) * wk1, sk, BM, L, 4)
        sq = fma_chain(xhq, _bf16(gsc * _bf16(xhk * wk1)) * wq1, sq, BM, L, 4)
    mk = _mean(sk, BM, L, D)
    mq = _mean(sq, BM, L, D)
    for k in range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        xhk = tl.load(KEY + base + col, mask=mask, other=0.0).to(tl.float32) * rk
        xhq = tl.load(X + base + col, mask=mask, other=0.0).to(tl.float32) * rq
        wk1 = _offset(WK, wbase + col, mask)
        wq1 = _offset(WQ, wbase + col, mask)
        gnk = _bf16(gsc * _bf16(xhq * wq1)) * wk1
        gnq = _bf16(gsc * _bf16(xhk * wk1)) * wq1
        dk = tl.fma(-xhk, mk, gnk) * rk
        dq = tl.fma(-xhq, mq, gnq) * rq
        tl.store(GRAD_KEY + base + col, dk.to(GRAD_KEY.dtype.element_ty), mask=mask)
        tl.store(GRAD_X + base + col, dq.to(GRAD_X.dtype.element_ty), mask=mask)


@triton.jit
def _weight_products(
    args,
    rows,
    row_mask,
    cols,
    cmask,
    C: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    SCORE: tl.constexpr,
):
    # native's weight-gradient products, grad.float() * normed: for the third
    # weight (grad_out, gated); with SCORE, for the key's and the query's,
    # whose norms' output gradients are bf16(grad_score_sum * the other
    # normed input)
    G_OUT, GATED, RSTD_C, GRAD_SCORE_SUM, KEY, X, WK, WQ, RSTD_K, RSTD_Q = args
    mask = row_mask[:, None] & cmask[None, :]
    offs = rows.to(tl.int64)[:, None] * C + cols[None, :]
    groups = rows.to(tl.int64)[:, None] * S + (cols // D)[None, :]
    if SCORE:
        gsc = tl.load(GRAD_SCORE_SUM + groups, mask=mask, other=0.0).to(tl.float32)
        xhk = tl.load(KEY + offs, mask=mask, other=0.0).to(tl.float32) * tl.load(
            RSTD_K + groups, mask=mask, other=0.0
        )
        xhq = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32) * tl.load(
            RSTD_Q + groups, mask=mask, other=0.0
        )
        wk1 = _offset(WK, cols[None, :], cmask[None, :])
        wq1 = _offset(WQ, cols[None, :], cmask[None, :])
        pk = _bf16(gsc * _bf16(xhq * wq1)) * xhk
        pq = _bf16(gsc * _bf16(xhk * wk1)) * xhq
    else:
        g = tl.load(G_OUT + offs, mask=mask, other=0.0).to(tl.float32)
        xhc = tl.load(GATED + offs, mask=mask, other=0.0).to(tl.float32) * tl.load(
            RSTD_C + groups, mask=mask, other=0.0
        )
        pk = g * xhc
        pq = pk
    return pk, pq


@triton.jit
def _weight_grad_partial_kernel(
    G_OUT,
    GATED,
    RSTD_C,
    GRAD_SCORE_SUM,
    KEY,
    X,
    WK,
    WQ,
    RSTD_K,
    RSTD_Q,
    PART,
    row0,
    T,
    stride,
    part_strides,
    C: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    SCORE: tl.constexpr,
):
    # One CTA z of ATen's column sum over T rows (from row0) of the third
    # weight's product, or (SCORE) of the key's and the query's: warp y sums
    # rows y + z * BH + (4 j + i) * stride into accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < C
    start = tl.arange(0, BH) + z * BH
    args = (G_OUT, GATED, RSTD_C, GRAD_SCORE_SUM, KEY, X, WK, WQ, RSTD_K, RSTD_Q)
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    b0 = tl.zeros([BH, CB], tl.float32)
    b1 = tl.zeros([BH, CB], tl.float32)
    b2 = tl.zeros([BH, CB], tl.float32)
    b3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r = start + 4 * j * stride
        p, q = _weight_products(args, row0 + r, r < T, cols, cmask, C, S, D, SCORE)
        a0 += p
        b0 += q
        r = r + stride
        p, q = _weight_products(args, row0 + r, r < T, cols, cmask, C, S, D, SCORE)
        a1 += p
        b1 += q
        r = r + stride
        p, q = _weight_products(args, row0 + r, r < T, cols, cmask, C, S, D, SCORE)
        a2 += p
        b2 += q
        r = r + stride
        p, q = _weight_products(args, row0 + r, r < T, cols, cmask, C, S, D, SCORE)
        a3 += p
        b3 += q
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)
    if SCORE:
        store_partials(
            PART + part_strides[0], b0, b1, b2, b3, z, cols, cmask, part_strides, BH, CB
        )


def _weight_grads(args, t: int, c: int, d: int, *, score: bool) -> torch.Tensor:
    """Weight gradients' fp32 column sums in ATen's order: ``[1, C]`` for the
    third weight, ``[2, C]`` (the key's, the query's) with ``score``. Native's
    autograd sums each fp32 product over T with ATen's reduction; this runs
    the same reduction without forming the product."""
    num_sums = 2 if score else 1
    dev = args[0].device
    out = torch.empty(num_sums, c, device=dev, dtype=torch.float32)
    cols_per_program = 128
    for k, (row0, n) in enumerate(row_pieces(t, c, element_size=4)):
        height, ctas, stride = column_sum_config(n, c, dev)
        part = partials(num_sums, c, height, ctas, dev)
        _weight_grad_partial_kernel[(triton.cdiv(c, cols_per_program), ctas)](
            *args,
            part,
            row0,
            n,
            stride,
            part.stride(),
            C=c,
            S=c // d,
            D=d,
            BH=height,
            CB=cols_per_program,
            SCORE=score,
            num_warps=4,
            enable_fp_fusion=False,
        )
        combine(part, out, ctas, accumulate=k > 0)
    return out


def covers(key_TC, x_TC, value_TD, *weights_C) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 key and x
    [T, C] with T >= 1, value [T, D] and weights [C], where C = S * D with
    S <= 4 and D a multiple of 8 from 128 below 12288."""
    tensors = (key_TC, x_TC, value_TD, *weights_C)
    if not all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in tensors):
        return False
    if key_TC.dim() != 2 or x_TC.shape != key_TC.shape or value_TD.dim() != 2:
        return False
    t, c = key_TC.shape
    d = value_TD.shape[1]
    return (
        t >= 1
        and value_TD.shape[0] == t
        and all(w.shape == (c,) for w in weights_C)
        and d % 8 == 0
        and d >= 128
        and 4 * d < 48 * 1024
        and c % d == 0
        and c // d <= 4
    )


def _launch(lanes, rows_per_program, num_warps, *, lanes_per_thread):
    # Launch shape only; the arithmetic order doesn't depend on it. Measured
    # on the uses' dims: forward one lane per thread, backward four.
    bm = rows_per_program or max(1, 128 // lanes)
    return bm, num_warps or max(1, bm * lanes // (32 * lanes_per_thread))


# The tensors ``forward`` saves for ``backward``, in this order.
SAVED = ("score_sum_TS", "rstd_k", "rstd_q", "rstd_c")


def forward(
    key_TC,
    x_TC,
    value_TD,
    norm_key_weight_C,
    norm_query_weight_C,
    norm_conv_weight_C,
    *,
    eps: float,
    cfg=None,
):
    """``(gated_TC, out_TC, saved)``; ``saved`` holds what ``backward`` needs
    besides the inputs and ``gated_TC``."""
    cfg = cfg or {}
    t, c = key_TC.shape
    d = value_TD.shape[1]
    s = c // d
    r = t * s
    dev = key_TC.device
    lanes = forward_lanes(d)
    sum_lanes = _row_sum_lanes(r, d)
    gated = torch.empty_like(key_TC)
    out = torch.empty_like(key_TC)
    score_sum = torch.empty(t, s, device=dev, dtype=key_TC.dtype)
    rstd_k, rstd_q, rstd_c = (
        torch.empty(r, device=dev, dtype=torch.float32) for _ in range(3)
    )
    # Launch shape only; the arithmetic order doesn't depend on it. Under
    # 2^15 rows (T = 4096 at S = 4) the forward is latency bound: one row per
    # warp, with each loop unrolled twice, keeps more loads in flight. Up to
    # 2^15 rows of D <= 3072 (one lane per thread) it also stages the row's
    # loads (``_forward_kernel``): 0.27-0.98x main's time from 16 to 8192
    # tokens at the uses' dims. Larger inputs keep the default shape, which
    # is faster there (the staged rows' registers cap the warps per SM).
    staged = cfg.get("staged", r <= 2**15 and lanes <= 32)
    small = staged or r < 2**15
    bm, warps = _launch(
        lanes,
        *cfg.get("forward", (1, 1) if small else (None, None)),
        lanes_per_thread=1,
    )
    _forward_kernel[(triton.cdiv(r, bm),)](
        key_TC,
        x_TC,
        value_TD,
        norm_key_weight_C,
        norm_query_weight_C,
        norm_conv_weight_C,
        gated,
        out,
        score_sum,
        rstd_k,
        rstd_q,
        rstd_c,
        eps,
        d**-0.5,
        r,
        S=s,
        D=d,
        L=lanes,
        K=triton.cdiv(d, _VEC * lanes),
        W=sum_lanes,
        J=triton.cdiv(d, 8 * sum_lanes),
        BM=bm,
        UNROLL=2 if small else 1,
        # L2 priorities: keep the key and x rows for the score's second read,
        # stream the outputs. They help the small, latency-bound launch only.
        KEEP="evict_last" if small else "",
        DROP="evict_first" if small else "",
        STAGED=staged,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    saved = dict(score_sum_TS=score_sum, rstd_k=rstd_k, rstd_q=rstd_q, rstd_c=rstd_c)
    return gated, out, saved


def backward(
    grad_gated_TC,
    grad_out_TC,
    key_TC,
    x_TC,
    value_TD,
    norm_key_weight_C,
    norm_query_weight_C,
    norm_conv_weight_C,
    gated_TC,
    saved,
    *,
    cfg=None,
):
    """Gradients of key, x, value and the three weights for ``forward``'s
    output gradients."""
    cfg = cfg or {}
    t, c = key_TC.shape
    d = value_TD.shape[1]
    s = c // d
    r = t * s
    lanes = backward_lanes(d, 4)
    kblocks = triton.cdiv(d, _VEC * lanes)
    sum_lanes = _row_sum_lanes(r, d)
    grad_score_sum = torch.empty_like(saved["score_sum_TS"])
    grad_value = torch.empty_like(value_TD)
    bt, warps = _launch(
        lanes, *cfg.get("gate_backward", (None, None)), lanes_per_thread=4
    )
    _gate_backward_kernel[(triton.cdiv(t, bt),)](
        grad_gated_TC,
        grad_out_TC,
        saved["score_sum_TS"],
        value_TD,
        norm_conv_weight_C,
        saved["rstd_c"],
        grad_score_sum,
        grad_value,
        t,
        d**-0.5,
        S=s,
        D=d,
        L=lanes,
        K=kblocks,
        W=sum_lanes,
        J=triton.cdiv(d, 8 * sum_lanes),
        BT=bt,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    grad_key = torch.empty_like(key_TC)
    grad_x = torch.empty_like(x_TC)
    bm, warps = _launch(
        lanes, *cfg.get("scores_backward", (None, None)), lanes_per_thread=4
    )
    _scores_backward_kernel[(triton.cdiv(r, bm),)](
        grad_score_sum,
        key_TC,
        x_TC,
        norm_key_weight_C,
        norm_query_weight_C,
        saved["rstd_k"],
        saved["rstd_q"],
        grad_key,
        grad_x,
        r,
        S=s,
        D=d,
        L=lanes,
        K=kblocks,
        BM=bm,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    args = (
        grad_out_TC,
        gated_TC,
        saved["rstd_c"],
        grad_score_sum,
        key_TC,
        x_TC,
        norm_key_weight_C,
        norm_query_weight_C,
        saved["rstd_k"],
        saved["rstd_q"],
    )
    sum_wc = _weight_grads(args, t, c, d, score=False)
    sum_wk, sum_wq = _weight_grads(args, t, c, d, score=True)
    # Separate casts: the gradients must not alias each other.
    grad_wk = sum_wk.to(norm_key_weight_C.dtype)
    grad_wq = sum_wq.to(norm_query_weight_C.dtype)
    grad_wc = sum_wc[0].to(norm_conv_weight_C.dtype)
    return grad_key, grad_x, grad_value, grad_wk, grad_wq, grad_wc
