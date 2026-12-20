# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``deepseek_v4_hc_split_sinkhorn`` that match its native
reference bit for bit on the validated environment below.

Dims: T tokens, M = 4 HC branches, C = 24 mixing logits per token: ``pre``'s
4, ``post``'s 4 and ``comb``'s 4 x 4.

Native (eager) runs one ATen kernel per op, each rounding to fp32:

- ``sigmoid`` is ``div.rn(1, 1 + expf(-x))``;
- softmax over a row of 4 (``softmax_warp_forward``) is ``expf(z - max)``
  per lane, then the 4 lanes' sum by a butterfly, ``(e0 + e2) + (e1 + e3)``,
  and ``div.rn(e, sum)``;
- a sum over ``comb``'s last dim (a row, contiguous) is 4 lanes from +0 and a
  halving tree, ``(v0 + v2) + (v1 + v3)`` (``_sum_lanes``); a sum over its
  dim -2 (a column, stride 4) is 4 accumulators from +0 added in order
  (``_sum_strided``).

Its backward replays autograd's formulas: for ``c / d`` with ``d`` a row's
or column's sum plus eps, ``c``'s gradient is ``g / d`` and ``d``'s is
``(-g) * ((c / d) / d)`` summed over the row or column (``sum_to_size``);
softmax's (``softmax_warp_backward`` on ``p = g * y``) is ``fma(-y,
sum(p), p)``, an FMA nvcc contracts; sigmoid's is ``(g * (1 - y)) * y``.
The parameters' gradients sum over T in ATen's orders: ``hc_base``'s are
column sums of ``[T, 4]`` and ``[T, 16]`` gradients
(``column_sum_order``), ``hc_scale``'s full sums of their products with
``mixes`` (``full_sum_order``).

Forward is one kernel, one token per thread. Backward is one per-token
kernel, which recomputes the forward, keeps the Sinkhorn states in a scratch
buffer and walks them back, then ATen-ordered sums over T: a partial and, with
several CTAs, a final kernel per sum.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0. These orders belong to ATen's kernels; other torch
builds can change them.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher
from torchtitan_kernels.kernels.triton import column_sum_order, full_sum_order
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    store_partials,
    warp_tree,
)
from torchtitan_kernels.kernels.triton.row_sum_order import tree

M = 4  # HC branches
C = (2 + M) * M  # mixing logits per token
# The most tokens: ATen sums the [T, 16] gradients in one 32-bit-indexed
# piece (and the full sums' 16 T values up to full_sum_order.MAX_VALUES).
MAX_T = (2**31 - 1) // (16 * 4)

# Launch shapes, tuned on GB300; they don't change the bits.
_BLOCK = 32  # tokens per per-token program, one per thread
_WARPS = 1
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# ATen's full sum reads 16-byte vectors from 128 values on
# (full_sum_order); below, one value per thread per step.
_MIN_VECTORIZED = 128


@triton.jit
def _sum_strided(a, b, c, d):
    # ATen's sum over a strided dim of 4: 4 accumulators from +0, one value
    # each, added in order.
    return (((0.0 + a) + (0.0 + b)) + (0.0 + c)) + (0.0 + d)


@triton.jit
def _sum_lanes(a, b, c, d):
    # ATen's sum over a contiguous dim of 4 (a reduction's block_x_reduce, a
    # softmax's warp_reduce): 4 lanes from +0, then a halving tree.
    return ((0.0 + a) + (0.0 + c)) + ((0.0 + b) + (0.0 + d))


@triton.jit
def _sigmoid(x):
    # ATen's fp32 sigmoid: 1 / (1 + expf(-x)), correctly rounded.
    return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _softmax4(z0, z1, z2, z3):
    m = tl.maximum(tl.maximum(z0, z1), tl.maximum(z2, z3))
    e0 = libdevice.exp(z0 - m)
    e1 = libdevice.exp(z1 - m)
    e2 = libdevice.exp(z2 - m)
    e3 = libdevice.exp(z3 - m)
    s = _sum_lanes(e0, e1, e2, e3)
    return (
        tl.math.div_rn(e0, s),
        tl.math.div_rn(e1, s),
        tl.math.div_rn(e2, s),
        tl.math.div_rn(e3, s),
    )


@triton.jit
def _softmax4_grad(y0, y1, y2, y3, g0, g1, g2, g3):
    # softmax_warp_backward on p = g * y: p - y * sum(p), contracted to an FMA.
    p0 = g0 * y0
    p1 = g1 * y1
    p2 = g2 * y2
    p3 = g3 * y3
    s = _sum_lanes(p0, p1, p2, p3)
    return (
        tl.fma(-y0, s, p0),
        tl.fma(-y1, s, p1),
        tl.fma(-y2, s, p2),
        tl.fma(-y3, s, p3),
    )


@triton.jit
def _divisor(a, b, c, d, eps, ROW: tl.constexpr):
    # A row's (contiguous) or column's (strided) sum, plus eps.
    if ROW:
        s = _sum_lanes(a, b, c, d)
    else:
        s = _sum_strided(a, b, c, d)
    return s + eps


@triton.jit
def _normalize4(a, b, c, d, eps, ROW: tl.constexpr):
    # One row or column of x / (x.sum(dim, keepdim=True) + eps).
    s = _divisor(a, b, c, d, eps, ROW)
    return (
        tl.math.div_rn(a, s),
        tl.math.div_rn(b, s),
        tl.math.div_rn(c, s),
        tl.math.div_rn(d, s),
    )


@triton.jit
def _normalize4_grad(a, b, c, d, ga, gb, gc, gd, eps, ROW: tl.constexpr):
    # The gradient of _normalize4's input for its output's gradient g: g / s
    # (div's self) plus the sum over the row or column of
    # (-g) * ((x / s) / s) (div's other, through sum_to_size and the sum).
    s = _divisor(a, b, c, d, eps, ROW)
    pa = (-ga) * tl.math.div_rn(tl.math.div_rn(a, s), s)
    pb = (-gb) * tl.math.div_rn(tl.math.div_rn(b, s), s)
    pc = (-gc) * tl.math.div_rn(tl.math.div_rn(c, s), s)
    pd = (-gd) * tl.math.div_rn(tl.math.div_rn(d, s), s)
    if ROW:
        gs = _sum_lanes(pa, pb, pc, pd)
    else:
        gs = _sum_strided(pa, pb, pc, pd)
    return (
        tl.math.div_rn(ga, s) + gs,
        tl.math.div_rn(gb, s) + gs,
        tl.math.div_rn(gc, s) + gs,
        tl.math.div_rn(gd, s) + gs,
    )


@triton.jit
def _load_logits(MIX, BASE, t, mask, s2):
    # comb's logits z = c * hc_scale[2] + hc_base[8:], row by row.
    row = MIX + t * 24 + 8
    z00 = tl.load(row + 0, mask=mask, other=0.0) * s2 + tl.load(BASE + 8)
    z01 = tl.load(row + 1, mask=mask, other=0.0) * s2 + tl.load(BASE + 9)
    z02 = tl.load(row + 2, mask=mask, other=0.0) * s2 + tl.load(BASE + 10)
    z03 = tl.load(row + 3, mask=mask, other=0.0) * s2 + tl.load(BASE + 11)
    z10 = tl.load(row + 4, mask=mask, other=0.0) * s2 + tl.load(BASE + 12)
    z11 = tl.load(row + 5, mask=mask, other=0.0) * s2 + tl.load(BASE + 13)
    z12 = tl.load(row + 6, mask=mask, other=0.0) * s2 + tl.load(BASE + 14)
    z13 = tl.load(row + 7, mask=mask, other=0.0) * s2 + tl.load(BASE + 15)
    z20 = tl.load(row + 8, mask=mask, other=0.0) * s2 + tl.load(BASE + 16)
    z21 = tl.load(row + 9, mask=mask, other=0.0) * s2 + tl.load(BASE + 17)
    z22 = tl.load(row + 10, mask=mask, other=0.0) * s2 + tl.load(BASE + 18)
    z23 = tl.load(row + 11, mask=mask, other=0.0) * s2 + tl.load(BASE + 19)
    z30 = tl.load(row + 12, mask=mask, other=0.0) * s2 + tl.load(BASE + 20)
    z31 = tl.load(row + 13, mask=mask, other=0.0) * s2 + tl.load(BASE + 21)
    z32 = tl.load(row + 14, mask=mask, other=0.0) * s2 + tl.load(BASE + 22)
    z33 = tl.load(row + 15, mask=mask, other=0.0) * s2 + tl.load(BASE + 23)
    return (
        z00, z01, z02, z03, z10, z11, z12, z13,
        z20, z21, z22, z23, z30, z31, z32, z33,
    )  # fmt: skip


@TritonLauncher
@triton.jit
def _forward_kernel(
    MIX, SCALE, BASE, PRE, POST, COMB, T, eps, ITERS: tl.constexpr, BLOCK: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = t < T
    s0 = tl.load(SCALE)
    s1 = tl.load(SCALE + 1)
    s2 = tl.load(SCALE + 2)
    for m in tl.static_range(4):
        a = tl.load(MIX + t * 24 + m, mask=mask, other=0.0) * s0 + tl.load(BASE + m)
        tl.store(PRE + t * 4 + m, _sigmoid(a) + eps, mask=mask)
        b = tl.load(MIX + t * 24 + 4 + m, mask=mask, other=0.0) * s1 + tl.load(
            BASE + 4 + m
        )
        tl.store(POST + t * 4 + m, 2.0 * _sigmoid(b), mask=mask)
    (
        c00, c01, c02, c03, c10, c11, c12, c13,
        c20, c21, c22, c23, c30, c31, c32, c33,
    ) = _load_logits(MIX, BASE, t, mask, s2)  # fmt: skip
    c00, c01, c02, c03 = _softmax4(c00, c01, c02, c03)
    c10, c11, c12, c13 = _softmax4(c10, c11, c12, c13)
    c20, c21, c22, c23 = _softmax4(c20, c21, c22, c23)
    c30, c31, c32, c33 = _softmax4(c30, c31, c32, c33)
    c00, c01, c02, c03 = c00 + eps, c01 + eps, c02 + eps, c03 + eps
    c10, c11, c12, c13 = c10 + eps, c11 + eps, c12 + eps, c13 + eps
    c20, c21, c22, c23 = c20 + eps, c21 + eps, c22 + eps, c23 + eps
    c30, c31, c32, c33 = c30 + eps, c31 + eps, c32 + eps, c33 + eps
    c00, c10, c20, c30 = _normalize4(c00, c10, c20, c30, eps, False)
    c01, c11, c21, c31 = _normalize4(c01, c11, c21, c31, eps, False)
    c02, c12, c22, c32 = _normalize4(c02, c12, c22, c32, eps, False)
    c03, c13, c23, c33 = _normalize4(c03, c13, c23, c33, eps, False)
    for _ in range(ITERS - 1):
        c00, c01, c02, c03 = _normalize4(c00, c01, c02, c03, eps, True)
        c10, c11, c12, c13 = _normalize4(c10, c11, c12, c13, eps, True)
        c20, c21, c22, c23 = _normalize4(c20, c21, c22, c23, eps, True)
        c30, c31, c32, c33 = _normalize4(c30, c31, c32, c33, eps, True)
        c00, c10, c20, c30 = _normalize4(c00, c10, c20, c30, eps, False)
        c01, c11, c21, c31 = _normalize4(c01, c11, c21, c31, eps, False)
        c02, c12, c22, c32 = _normalize4(c02, c12, c22, c32, eps, False)
        c03, c13, c23, c33 = _normalize4(c03, c13, c23, c33, eps, False)
    out = COMB + t * 16
    tl.store(out + 0, c00, mask=mask)
    tl.store(out + 1, c01, mask=mask)
    tl.store(out + 2, c02, mask=mask)
    tl.store(out + 3, c03, mask=mask)
    tl.store(out + 4, c10, mask=mask)
    tl.store(out + 5, c11, mask=mask)
    tl.store(out + 6, c12, mask=mask)
    tl.store(out + 7, c13, mask=mask)
    tl.store(out + 8, c20, mask=mask)
    tl.store(out + 9, c21, mask=mask)
    tl.store(out + 10, c22, mask=mask)
    tl.store(out + 11, c23, mask=mask)
    tl.store(out + 12, c30, mask=mask)
    tl.store(out + 13, c31, mask=mask)
    tl.store(out + 14, c32, mask=mask)
    tl.store(out + 15, c33, mask=mask)


@triton.jit
def _store16(
    P,
    BLOCK: tl.constexpr,
    c00,
    c01,
    c02,
    c03,
    c10,
    c11,
    c12,
    c13,
    c20,
    c21,
    c22,
    c23,
    c30,
    c31,
    c32,
    c33,
):
    # One state, [16, BLOCK] in this program's scratch (each thread its own
    # token's column, so no mask: the buffer covers whole programs).
    lane = tl.arange(0, BLOCK)
    tl.store(P + 0 * BLOCK + lane, c00)
    tl.store(P + 1 * BLOCK + lane, c01)
    tl.store(P + 2 * BLOCK + lane, c02)
    tl.store(P + 3 * BLOCK + lane, c03)
    tl.store(P + 4 * BLOCK + lane, c10)
    tl.store(P + 5 * BLOCK + lane, c11)
    tl.store(P + 6 * BLOCK + lane, c12)
    tl.store(P + 7 * BLOCK + lane, c13)
    tl.store(P + 8 * BLOCK + lane, c20)
    tl.store(P + 9 * BLOCK + lane, c21)
    tl.store(P + 10 * BLOCK + lane, c22)
    tl.store(P + 11 * BLOCK + lane, c23)
    tl.store(P + 12 * BLOCK + lane, c30)
    tl.store(P + 13 * BLOCK + lane, c31)
    tl.store(P + 14 * BLOCK + lane, c32)
    tl.store(P + 15 * BLOCK + lane, c33)


@triton.jit
def _load16(P, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    return (
        tl.load(P + 0 * BLOCK + lane), tl.load(P + 1 * BLOCK + lane),
        tl.load(P + 2 * BLOCK + lane), tl.load(P + 3 * BLOCK + lane),
        tl.load(P + 4 * BLOCK + lane), tl.load(P + 5 * BLOCK + lane),
        tl.load(P + 6 * BLOCK + lane), tl.load(P + 7 * BLOCK + lane),
        tl.load(P + 8 * BLOCK + lane), tl.load(P + 9 * BLOCK + lane),
        tl.load(P + 10 * BLOCK + lane), tl.load(P + 11 * BLOCK + lane),
        tl.load(P + 12 * BLOCK + lane), tl.load(P + 13 * BLOCK + lane),
        tl.load(P + 14 * BLOCK + lane), tl.load(P + 15 * BLOCK + lane),
    )  # fmt: skip


@TritonLauncher
@triton.jit
def _backward_kernel(
    MIX,
    SCALE,
    BASE,
    GPRE,
    GPOST,
    GCOMB,
    GMIX,
    GSUM,
    SCRATCH,
    T,
    eps,
    ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Per token: mixes' gradient into GMIX, and into GSUM [T, 24] the
    # gradients native sums over T (sigmoid's and softmax's backward).
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BLOCK + tl.arange(0, BLOCK)
    mask = t < T
    s0 = tl.load(SCALE)
    s1 = tl.load(SCALE + 1)
    s2 = tl.load(SCALE + 2)
    for m in tl.static_range(4):
        a = tl.load(MIX + t * 24 + m, mask=mask, other=0.0) * s0 + tl.load(BASE + m)
        y = _sigmoid(a)
        g = tl.load(GPRE + t * 4 + m, mask=mask, other=0.0)
        ga = (g * (1.0 - y)) * y
        tl.store(GSUM + t * 24 + m, ga, mask=mask)
        tl.store(GMIX + t * 24 + m, ga * s0, mask=mask)
        b = tl.load(MIX + t * 24 + 4 + m, mask=mask, other=0.0) * s1 + tl.load(
            BASE + 4 + m
        )
        y = _sigmoid(b)
        g = tl.load(GPOST + t * 4 + m, mask=mask, other=0.0) * 2.0
        gb = (g * (1.0 - y)) * y
        tl.store(GSUM + t * 24 + 4 + m, gb, mask=mask)
        tl.store(GMIX + t * 24 + 4 + m, gb * s1, mask=mask)
    # Recompute comb's forward, keeping the state before each normalization.
    (
        y00, y01, y02, y03, y10, y11, y12, y13,
        y20, y21, y22, y23, y30, y31, y32, y33,
    ) = _load_logits(MIX, BASE, t, mask, s2)  # fmt: skip
    y00, y01, y02, y03 = _softmax4(y00, y01, y02, y03)
    y10, y11, y12, y13 = _softmax4(y10, y11, y12, y13)
    y20, y21, y22, y23 = _softmax4(y20, y21, y22, y23)
    y30, y31, y32, y33 = _softmax4(y30, y31, y32, y33)
    c00, c01, c02, c03 = y00 + eps, y01 + eps, y02 + eps, y03 + eps
    c10, c11, c12, c13 = y10 + eps, y11 + eps, y12 + eps, y13 + eps
    c20, c21, c22, c23 = y20 + eps, y21 + eps, y22 + eps, y23 + eps
    c30, c31, c32, c33 = y30 + eps, y31 + eps, y32 + eps, y33 + eps
    STATES: tl.constexpr = 2 * ITERS - 1
    scratch = SCRATCH + pid * (STATES * 16 * BLOCK)
    _store16(
        scratch, BLOCK, c00, c01, c02, c03, c10, c11, c12, c13,
        c20, c21, c22, c23, c30, c31, c32, c33,
    )  # fmt: skip
    c00, c10, c20, c30 = _normalize4(c00, c10, c20, c30, eps, False)
    c01, c11, c21, c31 = _normalize4(c01, c11, c21, c31, eps, False)
    c02, c12, c22, c32 = _normalize4(c02, c12, c22, c32, eps, False)
    c03, c13, c23, c33 = _normalize4(c03, c13, c23, c33, eps, False)
    for i in range(ITERS - 1):
        _store16(
            scratch + (2 * i + 1) * (16 * BLOCK), BLOCK,
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
        )  # fmt: skip
        c00, c01, c02, c03 = _normalize4(c00, c01, c02, c03, eps, True)
        c10, c11, c12, c13 = _normalize4(c10, c11, c12, c13, eps, True)
        c20, c21, c22, c23 = _normalize4(c20, c21, c22, c23, eps, True)
        c30, c31, c32, c33 = _normalize4(c30, c31, c32, c33, eps, True)
        _store16(
            scratch + (2 * i + 2) * (16 * BLOCK), BLOCK,
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
        )  # fmt: skip
        if i < ITERS - 2:
            c00, c10, c20, c30 = _normalize4(c00, c10, c20, c30, eps, False)
            c01, c11, c21, c31 = _normalize4(c01, c11, c21, c31, eps, False)
            c02, c12, c22, c32 = _normalize4(c02, c12, c22, c32, eps, False)
            c03, c13, c23, c33 = _normalize4(c03, c13, c23, c33, eps, False)
    # Walk the normalizations back: state k fed a column normalization for
    # even k, a row one for odd k.
    gp = GCOMB + t * 16
    g00 = tl.load(gp + 0, mask=mask, other=0.0)
    g01 = tl.load(gp + 1, mask=mask, other=0.0)
    g02 = tl.load(gp + 2, mask=mask, other=0.0)
    g03 = tl.load(gp + 3, mask=mask, other=0.0)
    g10 = tl.load(gp + 4, mask=mask, other=0.0)
    g11 = tl.load(gp + 5, mask=mask, other=0.0)
    g12 = tl.load(gp + 6, mask=mask, other=0.0)
    g13 = tl.load(gp + 7, mask=mask, other=0.0)
    g20 = tl.load(gp + 8, mask=mask, other=0.0)
    g21 = tl.load(gp + 9, mask=mask, other=0.0)
    g22 = tl.load(gp + 10, mask=mask, other=0.0)
    g23 = tl.load(gp + 11, mask=mask, other=0.0)
    g30 = tl.load(gp + 12, mask=mask, other=0.0)
    g31 = tl.load(gp + 13, mask=mask, other=0.0)
    g32 = tl.load(gp + 14, mask=mask, other=0.0)
    g33 = tl.load(gp + 15, mask=mask, other=0.0)
    for kk in range(STATES):
        k = STATES - 1 - kk
        (
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
        ) = _load16(scratch + k * (16 * BLOCK), BLOCK)  # fmt: skip
        if k % 2 == 1:
            g00, g01, g02, g03 = _normalize4_grad(
                c00, c01, c02, c03, g00, g01, g02, g03, eps, True
            )
            g10, g11, g12, g13 = _normalize4_grad(
                c10, c11, c12, c13, g10, g11, g12, g13, eps, True
            )
            g20, g21, g22, g23 = _normalize4_grad(
                c20, c21, c22, c23, g20, g21, g22, g23, eps, True
            )
            g30, g31, g32, g33 = _normalize4_grad(
                c30, c31, c32, c33, g30, g31, g32, g33, eps, True
            )
        else:
            g00, g10, g20, g30 = _normalize4_grad(
                c00, c10, c20, c30, g00, g10, g20, g30, eps, False
            )
            g01, g11, g21, g31 = _normalize4_grad(
                c01, c11, c21, c31, g01, g11, g21, g31, eps, False
            )
            g02, g12, g22, g32 = _normalize4_grad(
                c02, c12, c22, c32, g02, g12, g22, g32, eps, False
            )
            g03, g13, g23, g33 = _normalize4_grad(
                c03, c13, c23, c33, g03, g13, g23, g33, eps, False
            )
    # softmax's backward (the + eps passes the gradient on), then the logits'.
    g00, g01, g02, g03 = _softmax4_grad(y00, y01, y02, y03, g00, g01, g02, g03)
    g10, g11, g12, g13 = _softmax4_grad(y10, y11, y12, y13, g10, g11, g12, g13)
    g20, g21, g22, g23 = _softmax4_grad(y20, y21, y22, y23, g20, g21, g22, g23)
    g30, g31, g32, g33 = _softmax4_grad(y30, y31, y32, y33, g30, g31, g32, g33)
    gs = GSUM + t * 24 + 8
    gm = GMIX + t * 24 + 8
    tl.store(gs + 0, g00, mask=mask)
    tl.store(gs + 1, g01, mask=mask)
    tl.store(gs + 2, g02, mask=mask)
    tl.store(gs + 3, g03, mask=mask)
    tl.store(gs + 4, g10, mask=mask)
    tl.store(gs + 5, g11, mask=mask)
    tl.store(gs + 6, g12, mask=mask)
    tl.store(gs + 7, g13, mask=mask)
    tl.store(gs + 8, g20, mask=mask)
    tl.store(gs + 9, g21, mask=mask)
    tl.store(gs + 10, g22, mask=mask)
    tl.store(gs + 11, g23, mask=mask)
    tl.store(gs + 12, g30, mask=mask)
    tl.store(gs + 13, g31, mask=mask)
    tl.store(gs + 14, g32, mask=mask)
    tl.store(gs + 15, g33, mask=mask)
    tl.store(gm + 0, g00 * s2, mask=mask)
    tl.store(gm + 1, g01 * s2, mask=mask)
    tl.store(gm + 2, g02 * s2, mask=mask)
    tl.store(gm + 3, g03 * s2, mask=mask)
    tl.store(gm + 4, g10 * s2, mask=mask)
    tl.store(gm + 5, g11 * s2, mask=mask)
    tl.store(gm + 6, g12 * s2, mask=mask)
    tl.store(gm + 7, g13 * s2, mask=mask)
    tl.store(gm + 8, g20 * s2, mask=mask)
    tl.store(gm + 9, g21 * s2, mask=mask)
    tl.store(gm + 10, g22 * s2, mask=mask)
    tl.store(gm + 11, g23 * s2, mask=mask)
    tl.store(gm + 12, g30 * s2, mask=mask)
    tl.store(gm + 13, g31 * s2, mask=mask)
    tl.store(gm + 14, g32 * s2, mask=mask)
    tl.store(gm + 15, g33 * s2, mask=mask)


@TritonLauncher
@triton.jit
def _column_partial_kernel(
    GSUM,
    PART,
    OUT,
    T,
    stride,
    part_strides,
    OFF: tl.constexpr,
    W: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    TAIL: tl.constexpr,
):
    # CTA z of ATen's sum over dim 0 of the contiguous [T, W] gradient at
    # columns OFF.. of GSUM: warp y adds rows y + z * BH + (4 j + i) * stride
    # into accumulator i, j in order. With TAIL (one CTA) its sums are final.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < W
    start = (tl.arange(0, BH) + z * BH).to(tl.int64)
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r = start + 4 * j * stride
        offs = r[:, None] * 24 + OFF + cols[None, :]
        mask = (r < T)[:, None] & cmask[None, :]
        a0 += tl.load(GSUM + offs, mask=mask, other=0.0)
        mask = (r + stride < T)[:, None] & cmask[None, :]
        a1 += tl.load(GSUM + offs + stride * 24, mask=mask, other=0.0)
        mask = (r + 2 * stride < T)[:, None] & cmask[None, :]
        a2 += tl.load(GSUM + offs + 2 * stride * 24, mask=mask, other=0.0)
        mask = (r + 3 * stride < T)[:, None] & cmask[None, :]
        a3 += tl.load(GSUM + offs + 3 * stride * 24, mask=mask, other=0.0)
    if TAIL:
        tl.store(OUT + cols, warp_tree(((a0 + a1) + a2) + a3, BH, CB), mask=cmask)
    else:
        store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@TritonLauncher
@triton.jit
def _full_sum_kernel(
    GSUM, MIX, OUT, n, ctas, OFF: tl.constexpr, W: tl.constexpr, THREADS: tl.constexpr
):
    # CTA z's sum of the n = W T products gradient * mixes at columns OFF..,
    # read in ATen's order of a contiguous [T, W] (16-byte vectors; thread x
    # of CTA z adds vectors z * THREADS + x + k * THREADS * ctas).
    z = tl.program_id(0)
    offs = tl.arange(0, 4 * THREADS)
    acc = tl.zeros([4 * THREADS], tl.float32)
    for b in range(z, tl.cdiv(n, 4 * THREADS), ctas):
        e = b.to(tl.int64) * (4 * THREADS) + offs
        m = e < n
        o = (e // W) * 24 + OFF + e % W
        acc += tl.load(GSUM + o, mask=m, other=0.0) * tl.load(
            MIX + o, mask=m, other=0.0
        )
    tl.store(OUT + z + tl.arange(0, 1), full_sum_order.cta_sum(acc, THREADS))


@TritonLauncher
@triton.jit
def _full_sum_small_kernel(
    GSUM, MIX, OUT, n, OFF: tl.constexpr, W: tl.constexpr, LANES: tl.constexpr
):
    # The sum of n < 128 products, which ATen reads without vectorizing:
    # LANES = last_pow2(n) threads, thread x adding values x and x + LANES
    # (from +0, into accumulators 0 and 1), then a halving tree.
    e = tl.arange(0, LANES)
    o = (e // W) * 24 + OFF + e % W
    m = e < n
    v0 = tl.load(GSUM + o, mask=m, other=0.0) * tl.load(MIX + o, mask=m, other=0.0)
    o = ((e + LANES) // W) * 24 + OFF + (e + LANES) % W
    m = e + LANES < n
    v1 = tl.load(GSUM + o, mask=m, other=0.0) * tl.load(MIX + o, mask=m, other=0.0)
    s = (0.0 + v0) + (0.0 + v1)
    tl.store(OUT + tl.arange(0, 1), tree(tl.reshape(s, [1, LANES]), 1, LANES))


@TritonLauncher
@triton.jit
def _full_combine_kernel(PART, OUT, ctas, THREADS: tl.constexpr):
    tl.store(OUT + tl.arange(0, 1), full_sum_order.combine(PART, ctas, THREADS, ""))


def covers(mixes_TC, hc_scale_3, hc_base_C, *, hc_mult, sinkhorn_iters, eps) -> bool:
    """Whether these kernels take the inputs: contiguous CUDA fp32
    ``mixes_TC`` [T, 24], ``hc_scale_3`` [3] and ``hc_base_C`` [24], with
    ``hc_mult`` 4, ``sinkhorn_iters`` >= 1 and 1 <= T <= ``MAX_T``."""
    tensors = (mixes_TC, hc_scale_3, hc_base_C)
    return (
        hc_mult == M
        and isinstance(sinkhorn_iters, int)
        and sinkhorn_iters >= 1
        and isinstance(eps, float)
        and all(
            x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()
            for x in tensors
        )
        and mixes_TC.dim() == 2
        and mixes_TC.shape[1] == C
        and 1 <= mixes_TC.shape[0] <= MAX_T
        and hc_scale_3.shape == (3,)
        and hc_base_C.shape == (C,)
    )


def forward(mixes_TC, hc_scale_3, hc_base_C, sinkhorn_iters, eps):
    """``(pre [T, 4], post [T, 4], comb [T, 4, 4])``, fp32."""
    t = mixes_TC.shape[0]
    pre = mixes_TC.new_empty(t, M)
    post = mixes_TC.new_empty(t, M)
    comb = mixes_TC.new_empty(t, M, M)
    _forward_kernel[(cdiv(t, _BLOCK),)](
        mixes_TC,
        hc_scale_3,
        hc_base_C,
        pre,
        post,
        comb,
        t,
        eps,
        ITERS=sinkhorn_iters,
        BLOCK=_BLOCK,
        num_warps=_WARPS,
        **_OPTIONS,
    )
    return pre, post, comb


def _column_sum(gsum, out, off, w):
    # ATen's sum over dim 0 of the [T, w] gradient at gsum[:, off:off + w].
    t = gsum.shape[0]
    warps, ctas, stride = column_sum_config(t, w, gsum.device)
    part = column_sum_order.partials(1, w, warps, ctas, gsum.device)
    cb = next_power_of_2(w)
    _column_partial_kernel[(1, ctas)](
        gsum,
        part,
        out,
        t,
        stride,
        part.stride(),
        OFF=off,
        W=w,
        BH=warps,
        CB=cb,
        TAIL=ctas == 1,
        num_warps=max(1, min(4, warps * cb // 32)),
        **_OPTIONS,
    )
    if ctas > 1:
        column_sum_order.combine(part, out.view(1, w), ctas, accumulate=False)


def _full_sum(gsum, mixes, out, off, w):
    # ATen's sum of all of the [T, w] products gradient * mixes at columns
    # off:off + w.
    n = gsum.shape[0] * w
    if n < _MIN_VECTORIZED:
        lanes = 1 << (n.bit_length() - 1)
        _full_sum_small_kernel[(1,)](
            gsum, mixes, out, n, OFF=off, W=w, LANES=lanes, num_warps=1, **_OPTIONS
        )
        return
    threads, ctas = full_sum_order.config(n, gsum.device)
    part = out if ctas == 1 else gsum.new_empty(ctas)
    _full_sum_kernel[(ctas,)](
        gsum,
        mixes,
        part,
        n,
        ctas,
        OFF=off,
        W=w,
        THREADS=threads,
        num_warps=4,
        **_OPTIONS,
    )
    if ctas > 1:
        _full_combine_kernel[(1,)](
            part, out, ctas, THREADS=threads, num_warps=1, **_OPTIONS
        )


def backward(
    grad_pre, grad_post, grad_comb, mixes_TC, hc_scale_3, hc_base_C, sinkhorn_iters, eps
):
    """``(grad_mixes, grad_hc_scale, grad_hc_base)`` for the outputs'
    gradients (contiguous fp32)."""
    t = mixes_TC.shape[0]
    programs = cdiv(t, _BLOCK)
    grad_mixes = torch.empty_like(mixes_TC)
    gsum = torch.empty_like(mixes_TC)
    scratch = mixes_TC.new_empty(programs * (2 * sinkhorn_iters - 1) * 16 * _BLOCK)
    _backward_kernel[(programs,)](
        mixes_TC,
        hc_scale_3,
        hc_base_C,
        grad_pre,
        grad_post,
        grad_comb,
        grad_mixes,
        gsum,
        scratch,
        t,
        eps,
        ITERS=sinkhorn_iters,
        BLOCK=_BLOCK,
        num_warps=_WARPS,
        **_OPTIONS,
    )
    grad_scale = torch.empty_like(hc_scale_3)
    grad_base = torch.empty_like(hc_base_C)
    for k, (off, w) in enumerate(((0, M), (M, M), (2 * M, M * M))):
        _column_sum(gsum, grad_base[off : off + w], off, w)
        _full_sum(gsum, mixes_TC, grad_scale[k : k + 1], off, w)
    return grad_mixes, grad_scale, grad_base
