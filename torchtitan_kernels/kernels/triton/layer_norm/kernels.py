# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``layer_norm`` that match its native reference,
``F.layer_norm``, bit for bit on the validated environment below.

Native runs ATen's vectorized LayerNorm kernels: the forward and the input
gradient in ``kernels/triton/layernorm_order.py``'s order, and the weight and
bias gradients in ``GammaBetaBackwardCUDAKernelTemplate``'s:

- each of its threads takes a column and adds, from +0, ``fma(g * (x -
  mean), rstd, s)`` and ``s + g`` over its rows in order: thread y of a
  ``[32, Y]`` block takes rows ``m + 8 y + i`` (``i < 8``) for ``m = 0, 8 Y,
  16 Y, ..``, with ``Y`` 1, 8, 16 or 32 as the rows number fewer than 64,
  128, 256 or more, and the Y sums add by a halving tree, rounded once;
- with more than 65536 rows and ``D / 32 < SMs / 2`` (integer divisions),
  ``P = min(32768 / ceil(D / 32), ceil(rows / 32))`` CTAs each add rows
  ``32 b + i + 32 P j`` (``i < 32``) into fp32
  partials, and its sum over dim 0 (``column_sum_order``) of the ``[P, D]``
  partials gives the gradient, cast to the parameter dtype.

These kernels:

- forward: ``R`` rows per program; the statistics on tiles in ATen's thread
  order (``_tile``), the output in a coalesced layout; writes each row's
  mean and rstd, which the custom op saves with the inputs. Few rows
  (``_forward_regs_launch``: up to 2048 of 512 < D <= 2048 with a weight,
  256 of 2048 < D <= 4096 without), ``_forward_regs_kernel``: x, the
  weight and the bias load together on the statistics' tiles and the output
  comes from those registers, one or two rows per program. At D = 128 (16-
  byte aligned rows, weight and bias), ``_forward_d128_kernel``: 8 rows of
  4 lanes (or, up to 8192 rows, 4 of 8 lanes) per one-warp program, each
  lane's part one asm block from its loads to its stores, launched as the
  compiled kernel after the first call.
- input gradient: ``R`` rows per program, or rows one at a time with each
  row in registers (``ONE_ROW``); in the partials case, program b is CTA b,
  takes its rows one at a time in order and also adds its partials.
- weight and bias gradients with one CTA: the input gradient launch's first
  programs, one per block of columns and thread y, pipelined, then the
  halving tree in a small kernel; with partials, their sum over dim 0 in
  ATen's order. For D 32 or 64 from 16385 rows (``CHAIN``), whose chains
  of over 512 rows would take the longest, the input gradient's programs
  also write each 8 rows' ``g * (x - mean)`` with a column's 8 values
  together and their rstd, and a launch of their own adds them, a program
  per thread y, block of columns and gradient, then the halving tree (a
  programmatic dependent launch, started early).

Every op rounds as native's does (no fma contraction besides ATen's own,
libdevice's rsqrt without flushing denormals).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait, libdevice
from triton.runtime import driver

from torchtitan_kernels.kernels.triton import layernorm_order
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    store_partials,
    warp_tree,
)
from torchtitan_kernels.kernels.triton.layernorm_order import (
    block_sum,
    CHUNK,
    grad_chunk,
    input_grad,
    welford_chunk,
    welford_last_chunk,
    welford_row,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import halving_tree, split8

# A row's chunks are unrolled; longer rows would spill.
_MAX_D = 8192
# ATen's weight-gradient partials: from this many rows, with few column
# blocks of 32 (fewer than half the SMs), at most this many CTAs.
_HUGE_ROWS = 64 * 1024
_MAX_PARTIAL_CTAS = 64 * 1024 // 2
# No fma contraction, and libdevice's rsqrt without flushing denormals.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _rows(row0, rows, S1, sx0, sx1, R: tl.constexpr):
    # The program's rows: their mask and offset in x ([rows / S1, S1, D]).
    row = row0 + tl.arange(0, R)
    rmask = row < rows
    lead = row // S1
    return row, rmask, lead * sx0 + (row - lead * S1) * sx1


@triton.jit
def _tile(
    k: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    TL: tl.constexpr,
    LJ: tl.constexpr,
):
    # Chunk k's columns as [T / LJ, 1, LJ, 4] (or [TL / LJ, ..] for the
    # partial last one, TL >= LJ): ATen's thread t = LJ * i + j at [i, :, j],
    # so a [T / LJ, R, LJ, 4] tile keeps i in registers and puts j and the
    # rows on lanes. Also the columns' mask.
    if k < D // CHUNK:
        I: tl.constexpr = T // LJ
    else:
        I: tl.constexpr = TL // LJ
    t = (
        tl.arange(0, I)[:, None, None, None] * LJ
        + tl.arange(0, LJ)[None, None, :, None]
    )
    col = k * CHUNK + t * 4 + tl.arange(0, 4)[None, None, None, :]
    return col, col < D


@triton.jit
def _by_thread(v, R: tl.constexpr):
    # A tile [I, R, LJ, 4] -> [R, I * LJ, 4], indexed by ATen's thread.
    I: tl.constexpr = v.shape[0]
    LJ: tl.constexpr = v.shape[2]
    return tl.reshape(tl.permute(v, (1, 0, 2, 3)), [R, I * LJ, 4])


@triton.jit
def _forward_kernel(
    X,
    W,
    B,
    OUT,
    MEAN,
    RSTD,
    rows,
    S1: tl.constexpr,
    sx0,
    sx1,
    eps,
    D: tl.constexpr,
    T: tl.constexpr,
    TL: tl.constexpr,
    CW: tl.constexpr,
    R: tl.constexpr,
    LJ: tl.constexpr,
    AFFINE: tl.constexpr,
):
    # A row is D // 512 whole chunks, then its partial last chunk (TL > 0),
    # each loaded as _tile's [threads / LJ, R, LJ, 4] for the statistics.
    # The partial chunk's threads TL: T, or the TL < T threads that can hold
    # some of it (with one chunk, the states keep only those).
    row, rmask, x_off = _rows(tl.program_id(0).to(tl.int64) * R, rows, S1, sx0, sx1, R)
    m = rmask[None, :, None, None]
    xp = X + x_off[None, :, None, None]
    TS: tl.constexpr = TL if D < CHUNK else T  # threads in the states
    mean = tl.zeros([R, TS], tl.float32)
    m2 = tl.zeros([R, TS], tl.float32)
    for k in tl.static_range(D // CHUNK + (TL > 0)):
        c, cm = _tile(k, D, T, TL, LJ)
        x = _by_thread(tl.load(xp + c, mask=m & cm, other=0.0).to(tl.float32), R)
        if k < D // CHUNK or TL == TS:
            mean, m2 = welford_chunk(x, mean, m2, R, k, D)
        else:
            mean, m2 = welford_last_chunk(x, mean, m2, R, D)
    mean, m2 = welford_row(mean, m2, R, D)
    rstd = libdevice.rsqrt(tl.math.div_rn(m2, D * 1.0) + eps)
    tl.store(MEAN + row, mean, mask=rmask)
    tl.store(RSTD + row, rstd, mask=rmask)
    # The output in another layout: R rows of CW columns.
    mean = mean[:, None]
    rstd = rstd[:, None]
    xr = X + x_off[:, None]
    op = OUT + row[:, None] * D
    for k in tl.static_range((D + CW - 1) // CW):
        c = k * CW + tl.arange(0, CW)[None, :]
        cm = c < D
        y = rstd * (
            tl.load(xr + c, mask=rmask[:, None] & cm, other=0.0).to(tl.float32) - mean
        )
        if AFFINE:
            w = tl.load(W + c, mask=cm, other=0.0).to(tl.float32)
            b = tl.load(B + c, mask=cm, other=0.0).to(tl.float32)
            y = tl.fma(w, y, b)
        tl.store(op + c, y.to(OUT.dtype.element_ty), mask=rmask[:, None] & cm)


@triton.jit
def _forward_regs_kernel(
    X,
    W,
    B,
    OUT,
    MEAN,
    RSTD,
    rows,
    S1: tl.constexpr,
    sx0,
    sx1,
    eps,
    D: tl.constexpr,
    T: tl.constexpr,
    R: tl.constexpr,
    LJ: tl.constexpr,
    AFFINE: tl.constexpr,
):
    # _forward_kernel's statistics for D > 512 (T = 128 threads), with every
    # load issued first (x, and the weight and bias on the same tiles) and
    # the output computed from those registers and stored on the tiles: a
    # launch of few rows waits on one round of loads, not on a second one
    # after the statistics. A partial last chunk is a whole chunk's tile,
    # masked (welford_chunk keeps the states of the threads past the row),
    # so no step moves the states between lanes or warps.
    row, rmask, x_off = _rows(tl.program_id(0).to(tl.int64) * R, rows, S1, sx0, sx1, R)
    m = rmask[None, :, None, None]
    xp = X + x_off[None, :, None, None]
    K: tl.constexpr = (D + CHUNK - 1) // CHUNK
    xs = ()
    ws = ()
    bs = ()
    for k in tl.static_range(K):
        c, cm = _tile(k, D, T, T, LJ)
        xs = xs + (tl.load(xp + c, mask=m & cm, other=0.0),)
        if AFFINE:
            ws = ws + (tl.load(W + c, mask=cm, other=0.0),)
            bs = bs + (tl.load(B + c, mask=cm, other=0.0),)
    mean = tl.zeros([R, T], tl.float32)
    m2 = tl.zeros([R, T], tl.float32)
    for k in tl.static_range(K):
        x = _by_thread(xs[k].to(tl.float32), R)
        mean, m2 = welford_chunk(x, mean, m2, R, k, D)
    mean, m2 = welford_row(mean, m2, R, D)
    rstd = libdevice.rsqrt(tl.math.div_rn(m2, D * 1.0) + eps)
    tl.store(MEAN + row, mean, mask=rmask)
    tl.store(RSTD + row, rstd, mask=rmask)
    mean = mean[None, :, None, None]
    rstd = rstd[None, :, None, None]
    op = OUT + row[None, :, None, None] * D
    for k in tl.static_range(K):
        c, cm = _tile(k, D, T, T, LJ)
        y = rstd * (xs[k].to(tl.float32) - mean)
        if AFFINE:
            y = tl.fma(ws[k].to(tl.float32), y, bs[k].to(tl.float32))
        tl.store(op + c, y.to(OUT.dtype.element_ty), mask=m & cm)


# D = 128 (the Kimi K3.1 indexer's key norm): a program of one warp takes 8
# rows of 4 lanes (or 4 rows of 8 lanes), and each lane's part is one asm
# block, from its loads to its stores. Lane j of a row loads the row's 16-byte
# vectors j + 4 i (i < 4; or j + 8 i, i < 2): ATen's threads t = 8 i + 2 j +
# e (or 16 i + 2 j + e), e < 2, with their 4 values each. ATen's order step
# by step:
#
# - each thread's Welford update over its 4 values, the two threads e = 0
#   and 1 of a vector as one packed f32x2 op (bitwise two scalar ops);
# - the combine tree's levels by thread distance: i's (16 and 8, or 16) in
#   registers, j's (4 and 2, or 8, 4 and 2) by butterfly shuffles, both
#   lanes of a pair combining in the same order (the lower one's state is
#   the tree's own, the upper one's its other; m2_other + m2_own commutes),
#   and level 1 (e = 0 with e = 1) in registers: every lane of the row ends
#   with the row's mean and m2;
# - ``div.rn(m2, 128)`` as the multiply by 2^-7, which rounds the same
#   exact value; libdevice's rsqrt without flushing denormals
#   (``rsqrt.approx.f32``);
# - the output from the loaded values in registers, x - mean as
#   ``sub.f32.bf16`` (the conversion is exact), packed f32x2 products and
#   fmas, rounded once per value.
#
# The weight and bias load with x, so a launch after an L2 flush waits on
# one round of loads, not two. Packed f32x2 arithmetic needs sm_100 or newer.
# Up to this many rows, 8 lanes per row (4 rows per program): a lane's chain
# is half as long, which a launch of at most 2048 programs waits on; above,
# 4 lanes (8 rows per program) take fewer instructions per row, which bound
# the larger launches (ncu, GB300: 3.2 vs 3.6 us at 4096 rows, 5.2 vs 4.6 us
# at 16384).
_D128_FEW_ROWS = 8192


def _d128_ptx(affine: bool, lanes: int) -> str:
    # $0: a dummy output; $1: the lane's first vector of x, $2: of the output
    # (l); $3, $4: the row's mean and rstd (l); $5: the row is in range, $6:
    # this lane stores the statistics (r); $7: eps (f); with affine, $8, $9:
    # the lane's first vectors of the weight and bias (l). Lane j of the row's
    # ``lanes`` holds its vectors j + lanes i, i < V.
    V = 16 // lanes
    s = [
        ".reg .pred p, ps, pu;",
        ".reg .b16 hl, hh;",
        ".reg .b32 x<%d>, w<%d>, b<%d>, o<4>, ln, u, cf;" % (4 * V, 4 * V, 4 * V),
        ".reg .f32 f0, f1, f2, f3, mo, mt, so, st, sd, sq, mean, m2, var, rstd;",
        ".reg .f32 pm0, pm1, ps0, ps1, mm0, mm1, ms0, ms1, dl, dh, yl, yh;",
        ".reg .f32 wl, wh, bl, bh;",
        ".reg .b64 V, D, T, Q, A, M<%d>, S<%d>, MO, MT, SP, Y, W2, B2, RSTD;" % (V, V),
        ".reg .b64 Z, ONE, HALF, THIRD, QUARTER, C4, C8, C16, C32;",
        "setp.ne.u32 p, $5, 0;",
        "setp.ne.u32 ps, $6, 0;",
    ]

    def vec(r, i):
        return "{%s%d, %s%d, %s%d, %s%d}" % (
            r,
            4 * i,
            r,
            4 * i + 1,
            r,
            4 * i + 2,
            r,
            4 * i + 3,
        )

    for i in range(V):
        s.append("@p ld.global.v4.b32 %s, [$1+%d];" % (vec("x", i), 16 * lanes * i))
    if affine:
        for i in range(V):
            for r, ptr in (("w", "$8"), ("b", "$9")):
                s.append(
                    "ld.global.v4.b32 %s, [%s+%d];" % (vec(r, i), ptr, 16 * lanes * i)
                )
    for name, hex_ in (
        ("Z", "00000000"),
        ("ONE", "3F800000"),
        ("HALF", "3F000000"),
        ("THIRD", "3EAAAAAB"),  # fl(1 / 3)
        ("QUARTER", "3E800000"),
        ("C4", "40800000"),
        ("C8", "41000000"),
        ("C16", "41800000"),
        ("C32", "42000000"),
    ):
        s += ["mov.b32 cf, 0f%s;" % hex_, "mov.b64 %s, {cf, cf};" % name]
    # Welford: value k of thread (i, e) is half k % 2 of word 4 i + 2 e + k // 2.
    for i in range(V):
        for k in range(4):
            lo, hi = "x%d" % (4 * i + k // 2), "x%d" % (4 * i + 2 + k // 2)
            if k % 2 == 0:
                s += [
                    "shl.b32 u, %s, 16;" % lo,
                    "mov.b32 f0, u;",
                    "shl.b32 u, %s, 16;" % hi,
                    "mov.b32 f1, u;",
                ]
            else:
                s += [
                    "and.b32 u, %s, 0xffff0000;" % lo,
                    "mov.b32 f0, u;",
                    "and.b32 u, %s, 0xffff0000;" % hi,
                    "mov.b32 f1, u;",
                ]
            s.append("mov.b64 V, {f0, f1};")
            m, q = "M%d" % i, "S%d" % i
            prev_m, prev_q = ("Z", "Z") if k == 0 else (m, q)
            rcp = ("ONE", "HALF", "THIRD", "QUARTER")[k]
            s += [
                "sub.rn.f32x2 D, V, %s;" % prev_m,
                "fma.rn.f32x2 %s, D, %s, %s;" % (m, rcp, prev_m),
                "sub.rn.f32x2 T, V, %s;" % m,
                "fma.rn.f32x2 %s, D, T, %s;" % (q, prev_q),
            ]

    def combine(m_own, m_other, s_sum, c, m_out, s_out):
        # cuWelfordCombine of two states of c values each: n_b = c / 2c
        return [
            "sub.rn.f32x2 D, %s, %s;" % (m_own, m_other),
            "fma.rn.f32x2 %s, D, HALF, %s;" % (m_out, m_other),
            "mul.rn.f32x2 Q, D, D;",
            "mul.rn.f32x2 Q, %s, Q;" % c,
            s_sum,
            "fma.rn.f32x2 %s, HALF, Q, A;" % s_out,
        ]

    # The tree's levels by thread distance 16, 8, 4, 2 (t = 2 lanes i + 2 j
    # + e): i's bits in registers, then j's by shuffles, each side holding
    # c = 4, 8, 16, 32 values.
    counts = iter(("C4", "C8", "C16", "C32"))
    half = V // 2
    while half:
        c = next(counts)
        for i in range(half):
            sum_ = "add.rn.f32x2 A, S%d, S%d;" % (i + half, i)
            s += combine("M%d" % i, "M%d" % (i + half), sum_, c, "M%d" % i, "S%d" % i)
        half //= 2
    s.append("mov.u32 ln, %laneid;")
    bit = lanes // 2
    while bit:
        c = next(counts)
        s += [
            "and.b32 u, ln, %d;" % bit,
            "setp.ne.u32 pu, u, 0;",
            "mov.b64 {mm0, mm1}, M0;",
            "mov.b64 {ms0, ms1}, S0;",
        ]
        for dst, src in (
            ("pm0", "mm0"),
            ("pm1", "mm1"),
            ("ps0", "ms0"),
            ("ps1", "ms1"),
        ):
            s.append(
                "shfl.sync.bfly.b32 %s, %s, %d, 0x1f, 0xffffffff;" % (dst, src, bit)
            )
        s += [
            "selp.f32 f0, pm0, mm0, pu;",
            "selp.f32 f1, pm1, mm1, pu;",
            "mov.b64 MO, {f0, f1};",
            "selp.f32 f2, mm0, pm0, pu;",
            "selp.f32 f3, mm1, pm1, pu;",
            "mov.b64 MT, {f2, f3};",
            "mov.b64 SP, {ps0, ps1};",
        ]
        s += combine("MO", "MT", "add.rn.f32x2 A, SP, S0;", c, "M0", "S0")
        bit //= 2
    # level 1: thread e = 0 (own) with e = 1, 64 values each
    s += [
        "mov.b64 {mo, mt}, M0;",
        "mov.b64 {so, st}, S0;",
        "sub.rn.f32 sd, mo, mt;",
        "fma.rn.f32 mean, sd, 0f3F000000, mt;",
        "mul.rn.f32 sq, sd, sd;",
        "mul.rn.f32 sq, 0f42800000, sq;",
        "add.rn.f32 m2, st, so;",
        "fma.rn.f32 m2, 0f3F000000, sq, m2;",
        "mul.rn.f32 var, m2, 0f3C000000;",
        "add.rn.f32 var, var, $7;",
        "rsqrt.approx.f32 rstd, var;",
        "@ps st.global.f32 [$3], mean;",
        "@ps st.global.f32 [$4], rstd;",
        "mov.b64 RSTD, {rstd, rstd};",
    ]
    for i in range(V):
        for q in range(4):
            k = 4 * i + q
            s += [
                "mov.b32 {hl, hh}, x%d;" % k,
                "sub.rn.f32.bf16 dl, hl, mean;",
                "sub.rn.f32.bf16 dh, hh, mean;",
                "mov.b64 D, {dl, dh};",
                "mul.rn.f32x2 Y, RSTD, D;",
            ]
            if affine:
                s += [
                    "shl.b32 u, w%d, 16;" % k,
                    "mov.b32 wl, u;",
                    "and.b32 u, w%d, 0xffff0000;" % k,
                    "mov.b32 wh, u;",
                    "shl.b32 u, b%d, 16;" % k,
                    "mov.b32 bl, u;",
                    "and.b32 u, b%d, 0xffff0000;" % k,
                    "mov.b32 bh, u;",
                    "mov.b64 W2, {wl, wh};",
                    "mov.b64 B2, {bl, bh};",
                    "fma.rn.f32x2 Y, W2, Y, B2;",
                ]
            s += ["mov.b64 {yl, yh}, Y;", "cvt.rn.bf16x2.f32 o%d, yh, yl;" % q]
        s.append("@p st.global.v4.b32 [$2+%d], {o0, o1, o2, o3};" % (16 * lanes * i))
    s.append("mov.b32 $0, 0;")
    return "{\n" + "\n".join(s) + "\n}"


# One constexpr global (Triton compares each global a kernel reads on every
# launch): the asm with and without a weight, at 4 and 8 lanes per row.
_D128_ASM = tl.constexpr(
    (_d128_ptx(True, 4), _d128_ptx(False, 4), _d128_ptx(True, 8), _d128_ptx(False, 8))
)


@triton.jit(do_not_specialize=["rows", "sx0", "sx1"])
def _forward_d128_kernel(
    X,
    W,
    B,
    OUT,
    MEAN,
    RSTD,
    rows,
    S1: tl.constexpr,
    sx0,
    sx1,
    eps,
    AFFINE: tl.constexpr,
    LANES: tl.constexpr,
):
    lane = tl.arange(0, 32)
    row = tl.program_id(0).to(tl.int64) * (32 // LANES) + lane // LANES
    j = lane % LANES
    lead = row // S1
    x = X + (lead * sx0 + (row - lead * S1) * sx1) + 8 * j
    valid = row < rows
    args = [
        x,
        OUT + row * 128 + 8 * j,
        MEAN + row,
        RSTD + row,
        valid.to(tl.int32),
        (valid & (j == 0)).to(tl.int32),
        tl.zeros([32], tl.float32) + eps,
    ]
    if AFFINE:
        tl.inline_asm_elementwise(
            _D128_ASM[0 if LANES == 4 else 2],
            "=r,l,l,l,l,r,r,f,l,l",
            args + [W + 8 * j + row * 0, B + 8 * j + row * 0],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        tl.inline_asm_elementwise(
            _D128_ASM[1 if LANES == 4 else 3],
            "=r,l,l,l,l,r,r,f",
            args,
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _row_sum(s, R: tl.constexpr, T: tl.constexpr):
    # block_sum over ATen's T threads given the first TV (s.shape[1]) of
    # them: with TV < T = 32, the others' +0 sums reach lanes [0, TV) at the
    # warp tree's first levels, which only turns a -0 into +0.
    TV: tl.constexpr = s.shape[1]
    if TV < T:
        tl.static_assert(T == 32)
        out = tl.reshape(halving_tree(s + 0.0, R, 1, TV) + 0.0, [R])
    else:
        out = block_sum(s, R)
    return out


@triton.jit
def _input_grad_rows(
    G,
    X,
    W,
    MEAN,
    RSTD,
    DX,
    SW,
    SB,
    rows,
    S1,
    sx0,
    sx1,
    p,
    P,
    D: tl.constexpr,
    T: tl.constexpr,
    R: tl.constexpr,
    AFFINE: tl.constexpr,
    PARTIALS: tl.constexpr,
    STAGES: tl.constexpr,
    CHAIN: tl.constexpr,
):
    # R rows for row block p of P; with PARTIALS (R = 1), p is ATen's
    # weight-gradient CTA p of P and also adds rows 32 p + i + 32 P j (i <
    # 32) in order into row p of the [P, D] fp32 partials SW and SB. With
    # CHAIN (R = 8), also writes the rows' g * (x - mean) as block p of the
    # [P, D, 8] fp32 SW (row i last) and their rstd as row p of the [P, 8]
    # fp32 SB, 0 for rows past the last, for _weight_chain_kernel.
    tl.static_assert(R == 1 or not PARTIALS)
    tl.static_assert(R == 8 or not CHAIN)
    # The threads that hold values: all T, or with CHAIN for D <= 64 (one
    # warp) only the first TV, the others' +0 sums added in _row_sum.
    TV: tl.constexpr = triton.next_power_of_2((D + 3) // 4) if CHAIN and D <= 64 else T
    col = tl.arange(0, TV)[:, None] * 4 + tl.arange(0, 4)[None, :]
    if PARTIALS:
        steps = 32 * tl.cdiv(rows - 32 * p, 32 * P)
    else:
        steps = 1
    w0 = tl.zeros([1, T, 4], tl.float32)
    w1 = tl.zeros([1, T, 4], tl.float32)
    w2 = tl.zeros([1, T, 4], tl.float32)
    w3 = tl.zeros([1, T, 4], tl.float32)
    w4 = tl.zeros([1, T, 4], tl.float32)
    b0 = tl.zeros([1, T, 4], tl.float32)
    b1 = tl.zeros([1, T, 4], tl.float32)
    b2 = tl.zeros([1, T, 4], tl.float32)
    b3 = tl.zeros([1, T, 4], tl.float32)
    b4 = tl.zeros([1, T, 4], tl.float32)
    for step in tl.range(steps, num_stages=STAGES):
        if PARTIALS:
            row0 = 32 * p + 32 * P * (step // 32) + step % 32
        else:
            row0 = p * R
        row, rmask, x_off = _rows(row0.to(tl.int64), rows, S1, sx0, sx1, R)
        xp = X + x_off[:, None, None] + col[None]
        gp = G + row[:, None, None] * D + col[None]
        mean = tl.load(MEAN + row, mask=rmask, other=0.0)[:, None]
        rstd = tl.load(RSTD + row, mask=rmask, other=0.0)[:, None]
        s1 = tl.zeros([R, TV], tl.float32)
        s2 = tl.zeros([R, TV], tl.float32)
        for k in tl.static_range((D + CHUNK - 1) // CHUNK):
            c = k * CHUNK
            cm = (c + col < D)[None]
            m = rmask[:, None, None] & cm
            dy = tl.load(gp + c, mask=m, other=0.0).to(tl.float32)
            if AFFINE:
                dy = dy * tl.load(W + c + col[None], mask=cm, other=0.0).to(tl.float32)
            x = tl.load(xp + c, mask=m, other=0.0).to(tl.float32)
            s1, s2 = grad_chunk(dy, x, mean, rstd, s1, s2, R)
        s1 = _row_sum(s1, R, T)[:, None, None]
        s2 = _row_sum(s2, R, T)[:, None, None]
        mean = mean[:, :, None]
        rstd = rstd[:, :, None]
        dp = DX + row[:, None, None] * D + col[None]
        for k in tl.static_range((D + CHUNK - 1) // CHUNK):
            c = k * CHUNK
            cm = (c + col < D)[None]
            m = rmask[:, None, None] & cm
            n_w = D * 1.0
            if AFFINE:
                n_w = n_w * tl.load(W + c + col[None], mask=cm, other=0.0).to(
                    tl.float32
                )
            dy = tl.load(gp + c, mask=m, other=0.0).to(tl.float32)
            x = tl.load(xp + c, mask=m, other=0.0).to(tl.float32)
            dx = input_grad(dy, n_w, x, mean, rstd, s1, s2, 1.0 / D)
            tl.store(dp + c, dx.to(DX.dtype.element_ty), mask=m)
            if CHAIN:
                i = tl.arange(0, 8)[:, None, None]
                off = (p.to(tl.int64) * D + c + col[None]) * 8 + i
                tl.store(SW + off, dy * (x - mean), mask=cm)
                if k == 0:
                    tl.store(SB + p * 8 + tl.arange(0, 8), tl.reshape(rstd, [8]))
            if PARTIALS:
                # a masked row loads 0: +0 leaves a sum unchanged
                if k == 0:
                    w0 = tl.fma(dy * (x - mean), rstd, w0)
                    b0 = b0 + dy
                elif k == 1:
                    w1 = tl.fma(dy * (x - mean), rstd, w1)
                    b1 = b1 + dy
                elif k == 2:
                    w2 = tl.fma(dy * (x - mean), rstd, w2)
                    b2 = b2 + dy
                elif k == 3:
                    w3 = tl.fma(dy * (x - mean), rstd, w3)
                    b3 = b3 + dy
                else:
                    w4 = tl.fma(dy * (x - mean), rstd, w4)
                    b4 = b4 + dy
    if PARTIALS:
        out = p.to(tl.int64) * D + col[None]
        for k in tl.static_range((D + CHUNK - 1) // CHUNK):
            cm = (k * CHUNK + col < D)[None]
            if k == 0:
                tl.store(SW + out, w0, mask=cm)
                tl.store(SB + out, b0, mask=cm)
            elif k == 1:
                tl.store(SW + out + CHUNK, w1, mask=cm)
                tl.store(SB + out + CHUNK, b1, mask=cm)
            elif k == 2:
                tl.store(SW + out + 2 * CHUNK, w2, mask=cm)
                tl.store(SB + out + 2 * CHUNK, b2, mask=cm)
            elif k == 3:
                tl.store(SW + out + 3 * CHUNK, w3, mask=cm)
                tl.store(SB + out + 3 * CHUNK, b3, mask=cm)
            else:
                tl.store(SW + out + 4 * CHUNK, w4, mask=cm)
                tl.store(SB + out + 4 * CHUNK, b4, mask=cm)


@triton.jit
def _piece(c0: tl.constexpr, N: tl.constexpr, T: tl.constexpr, D: tl.constexpr):
    # Chunks c0 .. c0 + N - 1 of a row as [N, T, 4] (chunk, ATen's thread,
    # value; the chunks in registers) and their mask.
    t = tl.arange(0, T)[None, :, None] * 4 + tl.arange(0, 4)[None, None, :]
    col = (c0 + tl.arange(0, N))[:, None, None] * CHUNK + t
    return col, col < D


@triton.jit
def _chunk_of(v, k: tl.constexpr):
    # Chunk k of an [N, T, 4] piece, [1, T, 4] (a sum with -0.0, exact).
    pick = tl.arange(0, v.shape[0])[:, None, None] == k
    return tl.sum(tl.where(pick, v, -0.0), axis=0, keep_dims=True)


@triton.jit
def _piece_sums(dy_w, xm, s1, s2, rstd, N: tl.constexpr):
    # The two sums over a piece's chunks, in order (x - mean given, mean 0).
    for k in tl.static_range(N):
        s1, s2 = grad_chunk(_chunk_of(dy_w, k), _chunk_of(xm, k), 0.0, rstd, s1, s2, 1)
    return s1, s2


@triton.jit
def _last_piece(
    NF: tl.constexpr, RL: tl.constexpr, WARPS: tl.constexpr, D: tl.constexpr
):
    # A row's partial last chunk NF as [RL, WARPS, 32, 4], ATen's thread 32
    # WARPS r + 32 w + l (repeat, warp, lane) at [r, w, l]: only the first RL
    # of the T / (32 WARPS) repeats, those with its values, take its
    # instructions. Also its mask.
    t = (
        tl.arange(0, RL)[:, None, None, None] * (32 * WARPS)
        + tl.arange(0, WARPS)[None, :, None, None] * 32
        + tl.arange(0, 32)[None, None, :, None]
    )
    col = NF * CHUNK + t * 4 + tl.arange(0, 4)[None, None, None, :]
    return col, col < D


@triton.jit
def _last_sums(dy_w, xm, s1, s2, rstd, RL: tl.constexpr, WARPS: tl.constexpr):
    # The partial last chunk's values (_last_piece) continue the [1, T]
    # sums of their threads, the first RL repeats of [T / (32 WARPS),
    # WARPS, 32]; the others' are unchanged (selects, and sums with -0.0).
    T: tl.constexpr = s1.shape[1]
    Q: tl.constexpr = T // (32 * WARPS * RL)
    s1q = tl.reshape(s1, [Q, RL, WARPS, 32])
    s2q = tl.reshape(s2, [Q, RL, WARPS, 32])
    first = tl.arange(0, Q)[:, None, None, None] == 0
    h1 = tl.reshape(tl.sum(tl.where(first, s1q, -0.0), axis=0), [RL * WARPS, 32])
    h2 = tl.reshape(tl.sum(tl.where(first, s2q, -0.0), axis=0), [RL * WARPS, 32])
    h1, h2 = grad_chunk(
        tl.reshape(dy_w, [RL * WARPS, 32, 4]),
        tl.reshape(xm, [RL * WARPS, 32, 4]),
        0.0,
        rstd,
        h1,
        h2,
        RL * WARPS,
    )
    s1q = tl.where(first, tl.reshape(h1, [1, RL, WARPS, 32]), s1q)
    s2q = tl.where(first, tl.reshape(h2, [1, RL, WARPS, 32]), s2q)
    return tl.reshape(s1q, [1, T]), tl.reshape(s2q, [1, T])


@triton.jit
def _input_grad_one_row(
    G,
    X,
    W,
    MEAN,
    RSTD,
    DX,
    SW,
    SB,
    rows,
    S1,
    sx0,
    sx1,
    p,
    P,
    D: tl.constexpr,
    T: tl.constexpr,
    U: tl.constexpr,
    AFFINE: tl.constexpr,
    PARTIALS: tl.constexpr,
    STAGES: tl.constexpr,
    LAST: tl.constexpr,
    WARPS: tl.constexpr,
):
    # Like _input_grad_rows, one row at a time (U per step, unrolled, the
    # steps' loads pipelined over STAGES), with T covering the lanes and
    # warps. A row is two pieces of NA and NB chunks (powers of 2, the
    # chunks in registers): the weights are loaded once, and each row's dy
    # and x - mean stay in registers from its sums to dx (and the partials).
    # With LAST, the pieces are the full chunks, and a partial last chunk is
    # a third piece on only the threads with its values (_last_piece).
    tl.static_assert(not LAST or D >= CHUNK)
    NK: tl.constexpr = D // CHUNK if LAST else (D + CHUNK - 1) // CHUNK
    NA: tl.constexpr = 1 << (NK.bit_length() - 1) if NK > 0 else 1
    NB: tl.constexpr = triton.next_power_of_2(NK - NA) if NK > NA else 0
    TL: tl.constexpr = (D - NK * CHUNK) // 4 if LAST else 0
    RL: tl.constexpr = (
        triton.next_power_of_2((TL + 32 * WARPS - 1) // (32 * WARPS)) if TL > 0 else 0
    )
    tl.static_assert(RL == 0 or T % (32 * WARPS * RL) == 0)
    ca, ma = _piece(0, NA, T, D)
    if AFFINE:
        wa = tl.load(W + ca, mask=ma, other=0.0).to(tl.float32)
    else:
        wa = tl.full(ca.shape, 1.0, tl.float32)
    acc_a = tl.zeros(ca.shape, tl.float32)
    sum_a = tl.zeros(ca.shape, tl.float32)
    if NB > 0:
        cb, mb = _piece(NA, NB, T, D)
        if AFFINE:
            wb = tl.load(W + cb, mask=mb, other=0.0).to(tl.float32)
        else:
            wb = tl.full(cb.shape, 1.0, tl.float32)
        acc_b = tl.zeros(cb.shape, tl.float32)
        sum_b = tl.zeros(cb.shape, tl.float32)
    if RL > 0:
        cl, ml = _last_piece(NK, RL, WARPS, D)
        if AFFINE:
            wl = tl.load(W + cl, mask=ml, other=0.0).to(tl.float32)
        else:
            wl = tl.full(cl.shape, 1.0, tl.float32)
        acc_l = tl.zeros(cl.shape, tl.float32)
        sum_l = tl.zeros(cl.shape, tl.float32)
    if PARTIALS:
        steps = (32 // U) * tl.cdiv(rows - 32 * p, 32 * P)
    else:
        steps = 1
    for step in tl.range(steps * U, loop_unroll_factor=U, num_stages=STAGES):
        if PARTIALS:
            r = (32 * p + 32 * P * (step // 32) + step % 32).to(tl.int64)
        else:
            r = (p * U + step).to(tl.int64)
        ok = r < rows
        lead = r // S1
        xr = X + lead * sx0 + (r - lead * S1) * sx1
        mean = tl.load(MEAN + r, mask=ok, other=0.0)
        rstd = tl.load(RSTD + r, mask=ok, other=0.0)
        s1 = tl.zeros([1, T], tl.float32)
        s2 = tl.zeros([1, T], tl.float32)
        # masked rows and columns load 0: +0 leaves a sum unchanged
        ga = tl.load(G + r * D + ca, mask=ma & ok, other=0.0).to(tl.float32)
        xa = tl.load(xr + ca, mask=ma & ok, other=0.0).to(tl.float32) - mean
        s1, s2 = _piece_sums(ga * wa if AFFINE else ga, xa, s1, s2, rstd, NA)
        if NB > 0:
            gb = tl.load(G + r * D + cb, mask=mb & ok, other=0.0).to(tl.float32)
            xb = tl.load(xr + cb, mask=mb & ok, other=0.0).to(tl.float32) - mean
            s1, s2 = _piece_sums(gb * wb if AFFINE else gb, xb, s1, s2, rstd, NB)
        if RL > 0:
            gl = tl.load(G + r * D + cl, mask=ml & ok, other=0.0).to(tl.float32)
            xl = tl.load(xr + cl, mask=ml & ok, other=0.0).to(tl.float32) - mean
            s1, s2 = _last_sums(gl * wl if AFFINE else gl, xl, s1, s2, rstd, RL, WARPS)
        s1 = tl.sum(block_sum(s1, 1))
        s2 = tl.sum(block_sum(s2, 1))
        # dx, with x - mean given and mean 0
        dx = input_grad(ga, D * wa, xa, 0.0, rstd, s1, s2, 1.0 / D)
        tl.store(DX + r * D + ca, dx.to(DX.dtype.element_ty), mask=ma & ok)
        if PARTIALS:
            acc_a = tl.fma(ga * xa, rstd, acc_a)
            sum_a = sum_a + ga
        if NB > 0:
            dx = input_grad(gb, D * wb, xb, 0.0, rstd, s1, s2, 1.0 / D)
            tl.store(DX + r * D + cb, dx.to(DX.dtype.element_ty), mask=mb & ok)
            if PARTIALS:
                acc_b = tl.fma(gb * xb, rstd, acc_b)
                sum_b = sum_b + gb
        if RL > 0:
            dx = input_grad(gl, D * wl, xl, 0.0, rstd, s1, s2, 1.0 / D)
            tl.store(DX + r * D + cl, dx.to(DX.dtype.element_ty), mask=ml & ok)
            if PARTIALS:
                acc_l = tl.fma(gl * xl, rstd, acc_l)
                sum_l = sum_l + gl
    if PARTIALS:
        tl.store(SW + p.to(tl.int64) * D + ca, acc_a, mask=ma)
        tl.store(SB + p.to(tl.int64) * D + ca, sum_a, mask=ma)
        if NB > 0:
            tl.store(SW + p.to(tl.int64) * D + cb, acc_b, mask=mb)
            tl.store(SB + p.to(tl.int64) * D + cb, sum_b, mask=mb)
        if RL > 0:
            tl.store(SW + p.to(tl.int64) * D + cl, acc_l, mask=ml)
            tl.store(SB + p.to(tl.int64) * D + cl, sum_l, mask=ml)


@triton.jit
def _weight_step(
    G,
    X,
    MEAN,
    RSTD,
    row,
    rows,
    S1,
    sx0,
    sx1,
    cols,
    cmask,
    dw,
    db,
    D: tl.constexpr,
    CB: tl.constexpr,
):
    # One step of a one-CTA weight-gradient thread: 8 consecutive rows
    # ([8, 1]), added in order.
    row = row.to(tl.int64)
    rm = row < rows
    lead = row // S1
    x_off = lead * sx0 + (row - lead * S1) * sx1
    g = tl.load(G + row * D + cols[None, :], mask=rm & cmask, other=0.0)
    x = tl.load(X + x_off + cols[None, :], mask=rm & cmask, other=0.0)
    mean = tl.load(MEAN + row, mask=rm, other=0.0)
    rstd = tl.broadcast_to(tl.load(RSTD + row, mask=rm, other=0.0), [8, CB])
    g = g.to(tl.float32)
    t = g * (x.to(tl.float32) - mean)
    # [8, CB] -> the 8 rows, in order
    g0, g1, g2, g3, g4, g5, g6, g7 = split8(tl.trans(g)[None], 1, CB)
    t0, t1, t2, t3, t4, t5, t6, t7 = split8(tl.trans(t)[None], 1, CB)
    r0, r1, r2, r3, r4, r5, r6, r7 = split8(tl.trans(rstd)[None], 1, CB)
    # masked rows load 0: +0 leaves a sum unchanged
    dw = tl.fma(t0, r0, dw)
    db = db + g0
    dw = tl.fma(t1, r1, dw)
    db = db + g1
    dw = tl.fma(t2, r2, dw)
    db = db + g2
    dw = tl.fma(t3, r3, dw)
    db = db + g3
    dw = tl.fma(t4, r4, dw)
    db = db + g4
    dw = tl.fma(t5, r5, dw)
    db = db + g5
    dw = tl.fma(t6, r6, dw)
    db = db + g6
    dw = tl.fma(t7, r7, dw)
    db = db + g7
    return dw, db


@triton.jit
def _weight_rows(
    G,
    X,
    MEAN,
    RSTD,
    SW,
    SB,
    rows,
    S1,
    sx0,
    sx1,
    cb,
    p,
    BY,
    D: tl.constexpr,
    CB: tl.constexpr,
    MS: tl.constexpr,
    STAGES: tl.constexpr,
):
    # ATen's weight and bias gradients with one CTA: its thread y of BY adds
    # rows m + 8 y + i, i < 8, for m = 0, 8 BY, 16 BY, .., in order. This is
    # thread y = p for columns cb * CB ..; it writes its sums to row p of the
    # [BY, D] fp32 SW and SB, which _thread_tree_kernel adds.
    cols = cb * CB + tl.arange(0, CB)
    cmask = cols[None, :] < D
    dw = tl.zeros([1, CB], tl.float32)
    db = tl.zeros([1, CB], tl.float32)
    rel = tl.arange(0, 8)[:, None]
    # MS of the thread's steps of 8 rows per iteration
    for m0 in tl.range(p * 8, rows, 8 * BY * MS, num_stages=STAGES):
        for s in tl.static_range(MS):
            dw, db = _weight_step(
                G,
                X,
                MEAN,
                RSTD,
                m0 + 8 * BY * s + rel,
                rows,
                S1,
                sx0,
                sx1,
                cols,
                cmask,
                dw,
                db,
                D,
                CB,
            )
    out = p.to(tl.int64) * D + cols[None, :]
    tl.store(SW + out, dw, mask=cmask)
    tl.store(SB + out, db, mask=cmask)


@triton.jit
def _weight_chain_kernel(
    TP,
    RP,
    G,
    SW,
    SB,
    rows,
    blocks,
    NCB,
    D: tl.constexpr,
    CB: tl.constexpr,
    MS: tl.constexpr,
    STAGES: tl.constexpr,
):
    # _weight_rows as separate weight and bias programs (the first and the
    # second NCB * 32): thread y = (pid // NCB) % 32 for columns (pid % NCB)
    # * CB .. adds its blocks b = m / 8 + y of rows m + 8 y + i in order (MS
    # per iteration), the weight's from _input_grad_rows' CHAIN blocks (a
    # lane's 8 rows of a column one vector), the bias's from g. The tree's
    # launch, a programmatic dependent launch, may start at once (it waits
    # for this one to end).
    gdc_launch_dependents()
    tl.static_assert(D % CB == 0)
    pid = tl.program_id(0)
    y = (pid // NCB) % 32
    cols = (pid % NCB) * CB + tl.arange(0, CB)
    acc = tl.zeros([1, CB], tl.float32)
    if pid < NCB * 32:
        lane = cols[:, None] * 8 + tl.arange(0, 8)[None, :]
        for b0 in tl.range(0, blocks, 32 * MS, num_stages=STAGES):
            for k in tl.static_range(MS):
                b = (b0 + 32 * k + y).to(tl.int64)
                t = tl.load(TP + b * D * 8 + lane)
                r = tl.load(RP + b * 8 + tl.arange(0, 8))
                r = tl.broadcast_to(r[None, :], [CB, 8])
                t0, t1, t2, t3, t4, t5, t6, t7 = split8(t[None], 1, CB)
                r0, r1, r2, r3, r4, r5, r6, r7 = split8(r[None], 1, CB)
                acc = tl.fma(t0, r0, acc)
                acc = tl.fma(t1, r1, acc)
                acc = tl.fma(t2, r2, acc)
                acc = tl.fma(t3, r3, acc)
                acc = tl.fma(t4, r4, acc)
                acc = tl.fma(t5, r5, acc)
                acc = tl.fma(t6, r6, acc)
                acc = tl.fma(t7, r7, acc)
        tl.store(SW + y * D + cols[None, :], acc)
    else:
        rel = tl.arange(0, 8)[:, None]
        for b0 in tl.range(0, blocks, 32 * MS, num_stages=STAGES):
            for k in tl.static_range(MS):
                row = (b0 + 32 * k + y).to(tl.int64) * 8 + rel
                g = tl.load(G + row * D + cols[None, :], mask=row < rows, other=0.0)
                # [8, CB] -> the 8 rows, in order
                g = tl.trans(g.to(tl.float32))[None]
                g0, g1, g2, g3, g4, g5, g6, g7 = split8(g, 1, CB)
                # masked rows load 0: +0 leaves a sum unchanged
                acc = acc + g0
                acc = acc + g1
                acc = acc + g2
                acc = acc + g3
                acc = acc + g4
                acc = acc + g5
                acc = acc + g6
                acc = acc + g7
        tl.store(SB + y * D + cols[None, :], acc)


@triton.jit
def _backward_kernel(
    G,
    X,
    W,
    MEAN,
    RSTD,
    DX,
    SW,
    SB,
    rows,
    S1: tl.constexpr,
    sx0,
    sx1,
    NCB,
    BY,
    D: tl.constexpr,
    T: tl.constexpr,
    R: tl.constexpr,
    AFFINE: tl.constexpr,
    PARTIALS: tl.constexpr,
    STAGES: tl.constexpr,
    WEIGHT: tl.constexpr,
    CB: tl.constexpr,
    WSTAGES: tl.constexpr,
    MS: tl.constexpr,
    ONE_ROW: tl.constexpr,
    CHAIN: tl.constexpr,
    LAST: tl.constexpr,
    WARPS: tl.constexpr,
):
    # With WEIGHT, the first NCB * BY programs are ATen's one-CTA weight and
    # bias gradient threads (_weight_rows; column block fastest), the rest
    # the input gradient's row blocks (_input_grad_rows): one launch, so
    # the long weight chains overlap the input gradient.
    pid = tl.program_id(0)
    if WEIGHT:
        if pid < NCB * BY:
            _weight_rows(
                G,
                X,
                MEAN,
                RSTD,
                SW,
                SB,
                rows,
                S1,
                sx0,
                sx1,
                pid % NCB,
                pid // NCB,
                BY,
                D,
                CB,
                MS,
                WSTAGES,
            )
        elif ONE_ROW:
            _input_grad_one_row(
                G,
                X,
                W,
                MEAN,
                RSTD,
                DX,
                SW,
                SB,
                rows,
                S1,
                sx0,
                sx1,
                pid - NCB * BY,
                tl.num_programs(0) - NCB * BY,
                D,
                T,
                R,
                AFFINE,
                PARTIALS,
                STAGES,
                LAST,
                WARPS,
            )
        else:
            _input_grad_rows(
                G,
                X,
                W,
                MEAN,
                RSTD,
                DX,
                SW,
                SB,
                rows,
                S1,
                sx0,
                sx1,
                pid - NCB * BY,
                tl.num_programs(0) - NCB * BY,
                D,
                T,
                R,
                AFFINE,
                PARTIALS,
                STAGES,
                CHAIN,
            )
    elif ONE_ROW:
        _input_grad_one_row(
            G,
            X,
            W,
            MEAN,
            RSTD,
            DX,
            SW,
            SB,
            rows,
            S1,
            sx0,
            sx1,
            pid,
            tl.num_programs(0),
            D,
            T,
            R,
            AFFINE,
            PARTIALS,
            STAGES,
            LAST,
            WARPS,
        )
    else:
        _input_grad_rows(
            G,
            X,
            W,
            MEAN,
            RSTD,
            DX,
            SW,
            SB,
            rows,
            S1,
            sx0,
            sx1,
            pid,
            tl.num_programs(0),
            D,
            T,
            R,
            AFFINE,
            PARTIALS,
            STAGES,
            CHAIN,
        )


@triton.jit
def _thread_tree_kernel(
    SW,
    SB,
    DW,
    DB,
    D: tl.constexpr,
    BY: tl.constexpr,
    CB: tl.constexpr,
    WAIT: tl.constexpr,
):
    # ATen's halving tree over its BY threads' sums ([BY, D] fp32), rounded
    # once into the gradients. With WAIT, a programmatic dependent launch of
    # _weight_chain_kernel, it first waits for that launch to end.
    if WAIT:
        gdc_wait()
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    off = tl.arange(0, BY)[:, None] * D + cols[None, :]
    m = cols[None, :] < D
    dw = warp_tree(tl.load(SW + off, mask=m, other=0.0), BY, CB)
    db = warp_tree(tl.load(SB + off, mask=m, other=0.0), BY, CB)
    tl.store(DW + cols, dw.to(DW.dtype.element_ty), mask=cols < D)
    tl.store(DB + cols, db.to(DB.dtype.element_ty), mask=cols < D)


@triton.jit
def _cta_sum_kernel(
    SW,
    SB,
    OUT_W,
    OUT_B,
    P,
    stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    ONE_CTA: tl.constexpr,
    STAGES: tl.constexpr,
):
    # ATen's sum over dim 0 of the [P, D] fp32 CTA partials SW and SB, CTA
    # z = program_id(1) of it for columns cb * CB ..: warp y adds rows y + z
    # * BH + (4 j + i) * stride into accumulator i (column_sum_order). With
    # one CTA, OUT_W and OUT_B are the gradients; else each sum's partials
    # (part_strides).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    first = tl.arange(0, BH) + z * BH
    w0 = tl.zeros([BH, CB], tl.float32)
    w1 = tl.zeros([BH, CB], tl.float32)
    w2 = tl.zeros([BH, CB], tl.float32)
    w3 = tl.zeros([BH, CB], tl.float32)
    b0 = tl.zeros([BH, CB], tl.float32)
    b1 = tl.zeros([BH, CB], tl.float32)
    b2 = tl.zeros([BH, CB], tl.float32)
    b3 = tl.zeros([BH, CB], tl.float32)
    for j in tl.range(0, tl.cdiv(P, 4 * stride), num_stages=STAGES):
        for i in tl.static_range(4):
            r = (first + (4 * j + i) * stride).to(tl.int64)
            m = (r < P)[:, None] & cmask[None, :]
            off = r[:, None] * D + cols[None, :]
            # masked rows load 0: +0 leaves an accumulator unchanged
            w = tl.load(SW + off, mask=m, other=0.0)
            b = tl.load(SB + off, mask=m, other=0.0)
            if i == 0:
                w0 += w
                b0 += b
            elif i == 1:
                w1 += w
                b1 += b
            elif i == 2:
                w2 += w
                b2 += b
            else:
                w3 += w
                b3 += b
    if ONE_CTA:
        w = warp_tree(((w0 + w1) + w2) + w3, BH, CB)
        b = warp_tree(((b0 + b1) + b2) + b3, BH, CB)
        tl.store(OUT_W + cols, w.to(OUT_W.dtype.element_ty), mask=cmask)
        tl.store(OUT_B + cols, b.to(OUT_B.dtype.element_ty), mask=cmask)
    else:
        store_partials(OUT_W, w0, w1, w2, w3, z, cols, cmask, part_strides, BH, CB)
        store_partials(OUT_B, b0, b1, b2, b3, z, cols, cmask, part_strides, BH, CB)


def _aligned(t: torch.Tensor) -> bool:
    # 8-byte aligned in its storage, as ATen's vectorized kernels need.
    return t.storage_offset() * t.element_size() % 8 == 0


def covers(x, weight, bias, normalized_shape) -> bool:
    """Whether these kernels take the inputs: bf16 ``x`` ``[..., D]`` (2-D or
    3-D, unit stride along D, aligned if contiguous), ``normalized_shape ==
    (D,)`` with D a multiple of 4 up to 8192, and bf16 contiguous aligned
    ``weight`` and ``bias`` ``[D]``, or both None: ATen's vectorized
    LayerNorm."""
    if x.dim() not in (2, 3) or x.numel() == 0:
        return False
    D = x.shape[-1]
    if (weight is None) != (bias is None):
        return False
    params = () if weight is None else (weight, bias)
    return (
        x.dtype == torch.bfloat16
        and tuple(normalized_shape) == (D,)
        and layernorm_order.covers(D)
        and D <= _MAX_D
        and x.stride(-1) == 1
        and (not x.is_contiguous() or _aligned(x))
        and all(
            p.dtype == torch.bfloat16
            and p.shape == (D,)
            and p.is_contiguous()
            and _aligned(p)
            for p in params
        )
    )


def _row_layout(x: torch.Tensor) -> tuple[int, int, int]:
    # (S1, sx0, sx1): row r of x is at (r // S1) * sx0 + (r % S1) * sx1; S1
    # is 1 (no division) when the rows are evenly spaced. The kernels take
    # S1 as a constant: the division compiles to a multiply and shifts.
    if x.dim() == 2:
        return 1, x.stride(0), 0
    if x.stride(0) == x.shape[1] * x.stride(1):
        return 1, x.stride(1), 0
    return x.shape[1], x.stride(0), x.stride(1)


def _row_tiles(D: int, lj: int) -> dict:
    # The row kernels' tiles: ATen's threads T; the threads TL of the
    # partial last chunk in the sums (0 for none); LJ threads of a row on
    # lanes (_tile); the CW columns of the elementwise tiles.
    T = layernorm_order.threads(D)
    last = layernorm_order.last_threads(D)
    vectors = (D - 1) % CHUNK.value // 4 + 1  # in the last chunk
    lj = min(lj, T)
    if D < CHUNK.value and vectors & (vectors - 1) == 0:
        # one chunk, on a power of 2 of the threads: the sums keep only them
        lj = min(lj, vectors)
        partial = vectors
    elif last >= lj and D > CHUNK.value:
        partial = last
    else:
        partial = T
    cw = min(CHUNK.value, triton.next_power_of_2(D))
    return dict(T=T, TL=partial if last else 0, LJ=lj, CW=cw)


def _forward_launch(D: int, *, affine: bool) -> dict:
    # Rows per program, ATen threads per row on lanes (LJ) and warps; tuned
    # on GB300 at 4k to 256k rows. They don't change the bits.
    if D <= 64:
        return dict(R=32, LJ=4, num_warps=4)
    if D <= 256:
        return dict(R=8, LJ=4, num_warps=1)
    if D <= 1024:
        return dict(R=4, LJ=8, num_warps=1)
    if D <= 2048 and not affine:
        return dict(R=1, LJ=32, num_warps=1)
    if D <= 1280:
        return dict(R=2, LJ=16, num_warps=1)
    if D <= 2048:
        return dict(R=8, LJ=8, num_warps=2)
    return dict(R=1, LJ=32, num_warps=2)


def _forward_regs_launch(D: int, *, affine: bool, rows: int) -> dict | None:
    # _forward_regs_kernel's launch where it beats _forward_launch's on GB300
    # (CUPTI kernel time after an L2 flush and after GEMMs, and 100 calls in
    # one CUDA graph), else None. With a weight, 512 < D <= 2048: a row per
    # program of 2 warps up to 1024 rows (2048 for D > 1280), then for D <=
    # 1024 2 rows per one-warp program up to 2048 rows. Without, 2048 < D <=
    # 4096: a row per program of 4 warps up to 256 rows. They don't change
    # the bits.
    if affine and CHUNK.value < D <= 2048:
        if rows <= 1024 or (D > 1280 and rows <= 2048):
            return dict(R=1, LJ=32, num_warps=2, regs=True)
        if D <= 1024 and rows <= 2048:
            return dict(R=2, LJ=16, num_warps=1, regs=True)
    if not affine and 2048 < D <= 4096 and rows <= 256:
        return dict(R=1, LJ=32, num_warps=4, regs=True)
    return None


# _forward_d128_kernel compiled for 16-byte aligned x, weight and bias, by
# device, S1, whether there's a weight and which of rows, sx0 and sx1 need 64
# bits: everything else Triton specializes it on is fixed (the dtypes, the
# alignment of the fresh outputs).
_D128_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _forward_d128(x, weight, bias, out, mean, rstd, rows: int, eps: float) -> bool:
    """Launch ``_forward_d128_kernel`` if its 16-byte loads take ``x``,
    ``weight`` and ``bias`` (each row 16-byte aligned); return whether it
    ran.

    A ``JITFunction`` launch specializes its arguments on every call: about
    10 us more host time than launching the compiled kernel, longer than the
    kernel takes on the GPU up to 64k rows. So the launch after the first
    is the compiled kernel's, as ``JITFunction.run`` does after its lookup.
    """
    S1, sx0, sx1 = _row_layout(x)
    if x.data_ptr() % 16 or sx0 % 8 or sx1 % 8:
        return False
    affine = weight is not None
    if affine and (weight.data_ptr() % 16 or bias.data_ptr() % 16):
        return False
    big = 2**31 - 1
    lanes = 8 if rows <= _D128_FEW_ROWS else 4
    args = (x, weight, bias, out, mean, rstd, rows, S1, sx0, sx1, eps, affine, lanes)
    device = torch.cuda.current_device()
    key = (device, S1, affine, lanes, rows > big, sx0 > big, sx1 > big)
    compiled = _D128_COMPILED.get(key)
    grid = triton.cdiv(rows, 32 // lanes)
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        _D128_COMPILED[key] = _forward_d128_kernel[(grid,)](
            *args, num_warps=1, **_OPTIONS
        )
        return True
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # Triton-internal; a public low-overhead launch API in Triton would
    # replace them.
    compiled.run(
        grid,
        1,
        1,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,  # no launch metadata or hooks
        None,
        None,
        *args,
    )
    return True


def forward(x, weight, bias, *, eps: float, launch: dict | None = None):
    """``(out, mean, rstd)``: the output, and each row's fp32 mean and
    rstd."""
    D = x.shape[-1]
    rows = x.numel() // D
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    mean = torch.empty(rows, device=x.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    if D == 128 and launch is None:
        if _forward_d128(x, weight, bias, out, mean, rstd, rows, eps):
            return out, mean, rstd
    if launch is None:
        launch = _forward_regs_launch(D, affine=weight is not None, rows=rows)
    launch = launch or _forward_launch(D, affine=weight is not None)
    tiles = _row_tiles(D, launch["LJ"])
    if launch.get("regs"):
        _forward_regs_kernel[(triton.cdiv(rows, launch["R"]),)](
            x,
            weight,
            bias,
            out,
            mean,
            rstd,
            rows,
            *_row_layout(x),
            eps,
            D=D,
            T=tiles["T"],
            LJ=tiles["LJ"],
            R=launch["R"],
            AFFINE=weight is not None,
            num_warps=launch["num_warps"],
            **_OPTIONS,
        )
        return out, mean, rstd
    _forward_kernel[(triton.cdiv(rows, launch["R"]),)](
        x,
        weight,
        bias,
        out,
        mean,
        rstd,
        rows,
        *_row_layout(x),
        eps,
        D=D,
        **tiles,
        R=launch["R"],
        AFFINE=weight is not None,
        num_warps=launch["num_warps"],
        **_OPTIONS,
    )
    return out, mean, rstd


def _backward_launch(D: int, *, rows: int, weight: bool, huge: bool) -> dict:
    # The input gradient's rows per program (or, ONE_ROW, unrolled per
    # step), warps and pipeline stages, and the columns per weight-gradient
    # program (CB), its stages (WSTAGES) and steps per stage (MS), and
    # whether ONE_ROW's partial last chunk is a piece of its own (LAST);
    # tuned on GB300 at 4k to 256k rows (the partials case at 65537 to 1M
    # rows). They don't change the bits.
    if huge:
        # ATen's CTAs are few (910 at D = 1152): their rows' loads pipelined
        # over STAGES keep enough of them in flight, and with 2 warps a
        # partial last chunk of up to 64 threads' values takes a repeat of
        # the threads, not 2 (LAST).
        if D <= 128:
            return dict(R=2, num_warps=1, ONE_ROW=True, STAGES=3)
        if D <= 256:
            return dict(R=4, num_warps=1, ONE_ROW=True)
        if D <= 512:
            return dict(R=1, num_warps=2, ONE_ROW=True, STAGES=5)
        if D <= 768:
            return dict(R=1, num_warps=2, ONE_ROW=True, STAGES=4, LAST=True)
        if D <= 1024:
            return dict(R=1, num_warps=1, ONE_ROW=True, STAGES=4)
        if D <= 1280:
            return dict(R=1, num_warps=2, ONE_ROW=True, STAGES=4, LAST=True)
        if D <= 1536 or D > 2048:
            return dict(R=1, num_warps=4, ONE_ROW=True, STAGES=4)
        return dict(R=4, num_warps=4, ONE_ROW=True)
    if not weight:
        if D <= 512:
            return dict(R=4 if D <= 128 else 2, num_warps=1)
        return dict(R=1, num_warps=4, ONE_ROW=True)
    if D <= 64 and D % 32 == 0 and rows > 16384:
        # weight chains of over 512 rows: the input gradient writes their
        # inputs per lane, and a launch of their own adds them (CHAIN)
        return dict(R=8, num_warps=2, CHAIN=True, CB=32, MS=8, WSTAGES=5)
    if D <= 256 and rows < 16384:
        return dict(R=2 if D == 128 else 8, num_warps=1, CB=32, WSTAGES=8)
    if D <= 256:
        # long weight-gradient chains: more of each thread's loads in flight
        if D <= 128:
            return dict(R=8, num_warps=1, CB=32, WSTAGES=3, MS=8)
        return dict(R=4, num_warps=1, CB=32, WSTAGES=4, MS=8)
    if D <= 1280:
        return dict(R=1, num_warps=2, CB=64, WSTAGES=4)
    return dict(R=2, num_warps=4, CB=128, WSTAGES=4, ONE_ROW=True)


def backward(grad, x, weight, mean, rstd, *, launch: dict | None = None):
    """``(grad_x,)``, with a weight ``(grad_x, grad_weight, grad_bias)``,
    from the contiguous output gradient."""
    D = x.shape[-1]
    rows = x.numel() // D
    dev = x.device
    grad_x = torch.empty(x.shape, device=dev, dtype=x.dtype)
    layout = _row_layout(x)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    # ATen's weight and bias gradients are its CTAs' partials from this many
    # rows with few column blocks, else one CTA's threads.
    huge = weight is not None and rows > _HUGE_ROWS and D // 32 < sm_count // 2
    launch = launch or _backward_launch(
        D, rows=rows, weight=weight is not None, huge=huge
    )
    T = layernorm_order.threads(D)
    one_cta = weight is not None and not huge
    chain = one_cta and launch.get("CHAIN", False)
    if huge:
        programs = min(_MAX_PARTIAL_CTAS // triton.cdiv(D, 32), triton.cdiv(rows, 32))
        # The input gradient's programs are the CTAs, adding their partials
        # (up to 5 chunks a row: D < 2432 with 152 SMs).
        assert D <= 5 * CHUNK.value
        grid = programs
        ncb = 0
    else:
        programs = 1 if rows < 64 else 8 if rows < 128 else 16 if rows < 256 else 32
        grid = triton.cdiv(rows, launch["R"])
        ncb = triton.cdiv(D, launch["CB"]) if one_cta else 0
        if chain:
            # The input gradient's programs are blocks of 8 rows (ATen's
            # threads' steps), as many as the weight chains' iterations
            # take; they also write the chains' inputs per lane.
            grid = triton.cdiv(rows, 256 * launch["MS"]) * 32 * launch["MS"]
            t_blocks = torch.empty(grid, D, 8, device=dev, dtype=torch.float32)
            rstd_blocks = torch.empty(grid, 8, device=dev, dtype=torch.float32)
        else:
            grid += ncb * programs
    if weight is not None:
        sums_w = torch.empty(programs, D, device=dev, dtype=torch.float32)
        sums_b = torch.empty_like(sums_w)
    else:
        sums_w = sums_b = None
    _backward_kernel[(grid,)](
        grad,
        x,
        weight,
        mean,
        rstd,
        grad_x,
        t_blocks if chain else sums_w,
        rstd_blocks if chain else sums_b,
        rows,
        *layout,
        ncb,
        programs,
        D=D,
        T=T,
        R=launch["R"],
        AFFINE=weight is not None,
        PARTIALS=huge,
        STAGES=launch.get("STAGES", 1),
        WEIGHT=one_cta and not chain,
        CB=launch.get("CB", 32),
        WSTAGES=launch.get("WSTAGES", 1),
        MS=launch.get("MS", 1),
        ONE_ROW=launch.get("ONE_ROW", False),
        CHAIN=chain,
        LAST=launch.get("LAST", False),
        WARPS=launch["num_warps"],
        num_warps=launch["num_warps"],
        **_OPTIONS,
    )
    if chain:
        _weight_chain_kernel[(2 * 32 * ncb,)](
            t_blocks,
            rstd_blocks,
            grad,
            sums_w,
            sums_b,
            rows,
            grid,
            ncb,
            D=D,
            CB=launch["CB"],
            MS=launch["MS"],
            STAGES=launch["WSTAGES"],
            num_warps=1,
            **_OPTIONS,
        )
    if weight is None:
        return (grad_x,)
    grad_w = torch.empty_like(weight)
    grad_b = torch.empty_like(weight)
    if huge:
        # ATen sums its CTAs' partials with its sum over dim 0, then casts.
        height, ctas, stride = column_sum_config(programs, D, dev)
        cb = max(4, 128 // height)
        one = ctas == 1
        out_w = grad_w if one else partials(1, D, height, ctas, dev)
        out_b = grad_b if one else partials(1, D, height, ctas, dev)
        _cta_sum_kernel[(triton.cdiv(D, cb), ctas)](
            sums_w,
            sums_b,
            out_w,
            out_b,
            programs,
            stride,
            out_w.stride() if not one else (0, 0, 0, 0),
            D=D,
            BH=height,
            CB=cb,
            ONE_CTA=one,
            STAGES=3,
            num_warps=max(1, height * cb // 128),
            **_OPTIONS,
        )
        if not one:
            combine(out_w, grad_w.view(1, D), ctas, accumulate=False)
            combine(out_b, grad_b.view(1, D), ctas, accumulate=False)
        return grad_x, grad_w, grad_b
    tree_cb = 16 if chain else 64
    _thread_tree_kernel[(triton.cdiv(D, tree_cb),)](
        sums_w,
        sums_b,
        grad_w,
        grad_b,
        D=D,
        BY=programs,
        CB=tree_cb,
        WAIT=chain,
        num_warps=1 if chain else 4,
        launch_pdl=chain,
        **_OPTIONS,
    )
    return grad_x, grad_w, grad_b
