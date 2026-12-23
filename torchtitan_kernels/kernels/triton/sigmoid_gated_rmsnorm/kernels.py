# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``sigmoid_gated_rmsnorm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) casts ``x``, the weight and the gate to fp32, runs torch's
native CuTe-DSL RMSNorm (torch._native) on the fp32 rows with the fp32 weight,
multiplies by ATen's fp32 sigmoid of the gate and casts back to bf16. In
backward it runs ATen's elementwise gradients of the cast, the product and the
sigmoid, then that RMSNorm's input and weight gradients. These kernels do the
whole forward in one pass and the backward in one pass plus the weight
gradient's final sum, with every rounding native makes:

- RMSNorm rows of V = 128 fp32, in the fused kernel's order
  (``kernels/triton/rmsnorm_order.py``): 16-byte vectors (4 fp32), 16 lanes
  per row; lane ``c`` holds vectors ``c`` and ``c + 16`` (columns ``4 c + e``
  and ``64 + 4 c + e``), adds an fp32 fma chain over them, and the lanes
  combine by halving tree. ``rstd = rsqrt.approx.ftz(div.rn(s, V) + eps)``;
  ``y = (x * rstd) * w``.
- ATen's sigmoid: ``1 / (1 + exp(-g))`` with CUDA's ``expf`` and IEEE
  division. ``out = bf16(y * sigmoid(g))``. The gate is bf16, so the sigmoid
  is a function of 16 bits, checked bit for bit on all 65536 of them: when
  the gates of an asm call (two rows of a thread) are all ``|g| < 87`` it
  takes libdevice's ``expf`` steps without ``.sat`` (a no-op there), adds the
  exponent scale to ``e``'s bits by one integer multiply-add (``e`` and ``e *
  2**n`` are normal there), and
  rounds ``1 / (1 + e)`` with one Newton step from ``rcp.approx``
  (``fma(r, fma(-d, r, 1), r)``, already ``div.rn``'s quotient for every such
  gate); otherwise the call runs libdevice's ``expf`` and ``div.rn``.
  The arithmetic is packed two elements per f32x2 instruction.
- Backward: ``dn = dy * s`` and ``ds = dy * y`` (the product's gradients),
  ``grad_gate = bf16((ds * (1 - s)) * s)`` (ATen's sigmoid backward); the
  norm's input gradient over the same lanes, ``s = fma(x * rstd, dn * w, s)``,
  ``mean = div.rn(s, V)``, ``grad_x = bf16(fma(-(x * rstd), mean, dn * w) *
  rstd)``.
- Weight gradient: the fused kernel's (``rmsnorm_order``): a persistent grid
  of ``min(M, 16 * SMs)`` programs over the M = T * H rows; program ``b``
  walks 8-row tiles ``b``, ``b + programs``, ...; each of its 8 row slots
  accumulates ``fma(dn, x * rstd, acc)`` over its rows, and the slots add in
  order 0..7 into the program's partial. ``reduce_rows_kernel`` sums the
  partials per column; ``grad_weight`` is that, cast to the weight's dtype.

Both directions load rows as int32 pairs of bf16 (lane ``c`` holds pairs
``2 c + j`` of each half, columns ``4 c + 2 j`` and ``+ 1``) and keep every
inline-asm operand in that layout split by pair, so ``tl.sum`` over the lanes
stays the halving tree.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import functools

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

from torchtitan_kernels.kernels.triton.exact_div import _asm, _expf_scalar
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    forward_lanes,
    reduce_rows_kernel,
    reduce_rows_layout,
    rsqrt_approx_ftz,
    weight_grad_programs,
)

V = 128  # the head dim every model normalizes (MODEL_DIMS)
_LANES = forward_lanes(V)
# The backward's lanes are the forward's at this width: one row layout, and
# 128 / 16 = 8 rows per tile of the weight gradient.
assert backward_lanes(V, 4) == forward_lanes(V)


@triton.jit
def _over_v(s):
    # div.rn(s, 128): 128 = 2**7, so this multiply rounds the same exact
    # quotient (subnormal, infinite and NaN included)
    return s * 0.0078125


@triton.jit
def _pair_cols(L: tl.constexpr = _LANES):
    # [16, 2]: lane c's bf16 pairs in one half of a row, int32 index 2 c + j
    # (columns 4 c + 2 j and 4 c + 2 j + 1)
    return tl.arange(0, L)[:, None] * 2 + tl.arange(0, 2)[None, :]


# The forward's PTX. Each call takes lane c's bf16 pairs of two rows (a
# thread holds two rows, or four with a warp per program): pairs 2 c + j of
# each row half, j = 0, 1, as int32.
_FWD_PAIRS = 4  # bf16 pairs of each row half per thread
_FWD_ROWS = 8  # rows per forward program

# Packed (f32x2) constants. MAGIC and K are libdevice expf's 0x4B400001 and
# 0x4B40007F less 127, so that the low bits of j are the exponent scale's
# biased exponent less 127, added to e's bits by one integer multiply-add.
_FWD_CONSTS = {
    "NC1": "BBBB989D",  # -log2(e) / 256
    "HALF": "3F000000",
    "C252": "437C0000",
    "MAGIC": "4B3FFF82",
    "K": "4B400000",
    "NL2E": "BFB8AA3B",  # -log2(e), high part
    "NL2ELO": "B2A57060",  # -log2(e), low part
    "ONE": "3F800000",
    "NEG1": "BF800000",
}


def _row_sums_ptx():
    # Two rows' sums of squares, each in its lane's fma chain over columns
    # 4 c .. 4 c + 3, then 64 + 4 c .. 64 + 4 c + 3 (one packed fma per pair
    # of rows), and each row's packed maximum of |gate| (u16x2). Outputs $0,
    # $1 = the chains (f32), $2, $3 = the maxima; inputs, two elements (rows)
    # each: x pairs a0, a1, b0, b1, then the gate pairs in the same order.
    s = [
        ".reg .b64 l, h, s;",
        ".reg .b32 u, v, w, z, a, m0, m1, t, sa, sb;",
        "mov.b64 s, 0;",
    ]
    for k in range(4):
        a, b = "$%d" % (4 + 2 * k), "$%d" % (5 + 2 * k)
        s += [
            "shl.b32 u, %s, 16;" % a,
            "shl.b32 v, %s, 16;" % b,
            "and.b32 w, %s, 0xFFFF0000;" % a,
            "and.b32 z, %s, 0xFFFF0000;" % b,
            "mov.b64 l, {u, v};",
            "mov.b64 h, {w, z};",
            "fma.rn.f32x2 s, l, l, s;",
            "fma.rn.f32x2 s, h, h, s;",
        ]
    for row in range(2):
        m = "m%d" % row
        for k in range(4):
            s += ["and.b32 a, $%d, 0x7FFF7FFF;" % (12 + 2 * k + row)]
            s += ["mov.b32 %s, a;" % m] if k == 0 else ["max.u16x2 %s, %s, a;" % (m, m)]
    # Bits 15 and 31 of the maxima are 0, so this adds 0 to the chains' bits;
    # it makes the row sums wait for the gates, which keeps ptxas from
    # sinking the gates' loads below the sums' shuffles.
    s += [
        "mov.b64 {sa, sb}, s;",
        "max.u32 t, m0, m1;",
        "and.b32 t, t, 0x80008000;",
        "add.u32 sa, sa, t;",
        "add.u32 sb, sb, t;",
        "mov.b32 $0, sa;",
        "mov.b32 $1, sb;",
        "mov.b32 $2, m0;",
        "mov.b32 $3, m1;",
    ]
    return _asm(s)


def _gate_ptx(packed_w):
    # bf16(((x * rstd) * w) * sigmoid(g)) for a thread's pairs. Outputs $0..$3
    # (half a), $4..$7 (half b): bf16 pairs; inputs per element: x pair a,
    # gate pair a, x pair b, gate pair b, rstd, then w low a, w high a, w low
    # b, w high b (fp32) or, packed_w, the weight's bf16 pairs a and b, then
    # the row's packed |gate| maximum.
    P = _FWD_PAIRS
    w_names = ["wa", "wb"] if packed_w else ["wla", "wha", "wlb", "whb"]
    names = ["xa", "ga", "xb", "gb", "r"] + w_names + ["m"]

    def op(name, k):
        return "$%d" % (2 * P + names.index(name) * P + k)

    s = [
        ".reg .pred p;",
        ".reg .b64 gx, x2, r2, w2, y, t, j, nf, rr, ee, nd, rc, er, q, o;",
        ".reg .b64 %s;" % ", ".join(_FWD_CONSTS),
        ".reg .f32 ga, xl, ea, eb, ra, rb, ol, oh, ta, jf, nff, rf, ef, scf, df, yl, yh, ql, qh;",
        ".reg .b32 u, v, ja, jb, ji, gi, m, mh, wu, wv;",
        ".reg .f32 wf;",
        "max.u16x2 m, %s, %s;" % (op("m", 0), op("m", 1)),
    ]
    for k in range(2, P):
        s += ["max.u16x2 m, m, %s;" % op("m", k)]
    # every |g| < 87 (bf16 0x42AE; inf and NaN are above it): the fast path
    s += [
        "shr.u32 mh, m, 16;",
        "and.b32 m, m, 0xFFFF;",
        "max.u32 m, m, mh;",
        "setp.lt.u32 p, m, 0x42AE;",
        "@!p bra SLOW_${:uid};",
    ]
    s += ["mov.b64 %s, {0f%s, 0f%s};" % (n, v, v) for n, v in _FWD_CONSTS.items()]
    elems = [(h, k) for h in "ab" for k in range(P)]
    for h, k in elems:
        x, g, r = op("x" + h, k), op("g" + h, k), op("r", k)
        out = "$%d" % ((0 if h == "a" else P) + k)
        s += [
            # y = (x * rstd) * w
            "shl.b32 u, %s, 16;" % x,
            "and.b32 v, %s, 0xFFFF0000;" % x,
            "mov.b64 x2, {u, v};",
            "mov.b64 r2, {%s, %s};" % (r, r),
        ]
        if packed_w:
            s += [
                "shl.b32 wu, %s, 16;" % op("w" + h, k),
                "and.b32 wv, %s, 0xFFFF0000;" % op("w" + h, k),
                "mov.b64 w2, {wu, wv};",
            ]
        else:
            s += ["mov.b64 w2, {%s, %s};" % (op("wl" + h, k), op("wh" + h, k))]
        s += [
            "mul.rn.f32x2 y, x2, r2;",
            "mul.rn.f32x2 y, y, w2;",
            # e = expf(-g), libdevice's steps without .sat (a no-op for
            # |g| < 87); its multiply by 2**(n - 127) is n - 127 added to e's
            # exponent bits (e and the product are normal there)
            "shl.b32 u, %s, 16;" % g,
            "and.b32 v, %s, 0xFFFF0000;" % g,
            "mov.b64 gx, {u, v};",
            "fma.rn.f32x2 t, gx, NC1, HALF;",
            "fma.rm.f32x2 j, t, C252, MAGIC;",
            "sub.rn.f32x2 nf, K, j;",
            "fma.rn.f32x2 rr, gx, NL2E, nf;",
            "fma.rn.f32x2 rr, gx, NL2ELO, rr;",
            "mov.b64 {ra, rb}, rr;",
            "ex2.approx.ftz.f32 ea, ra;",
            "ex2.approx.ftz.f32 eb, rb;",
            "mov.b64 {ja, jb}, j;",
            "mov.b32 u, ea;",
            "mov.b32 v, eb;",
            "mad.lo.u32 u, ja, 8388608, u;",
            "mad.lo.u32 v, jb, 8388608, v;",
            "mov.b64 ee, {u, v};",
            # q = div.rn(1, 1 + e): one Newton step from rcp.approx is already
            # correctly rounded for every bf16 gate with |g| < 87
            "sub.rn.f32x2 nd, NEG1, ee;",
            "mov.b64 {ra, rb}, nd;",
            "neg.f32 ra, ra;",
            "neg.f32 rb, rb;",
            "rcp.approx.ftz.f32 ra, ra;",
            "rcp.approx.ftz.f32 rb, rb;",
            "mov.b64 rc, {ra, rb};",
            "fma.rn.f32x2 er, nd, rc, ONE;",
            "fma.rn.f32x2 q, rc, er, rc;",
            "mul.rn.f32x2 o, y, q;",
            "mov.b64 {ol, oh}, o;",
            "cvt.rn.bf16x2.f32 %s, oh, ol;" % out,
        ]
    # else the whole call: libdevice's expf (with .sat) and div.rn, per element
    s += ["bra DONE_${:uid};", "SLOW_${:uid}:"]
    for h, k in elems:
        x, g, r = op("x" + h, k), op("g" + h, k), op("r", k)
        out = "$%d" % ((0 if h == "a" else P) + k)
        for unpack, w, q, y in (
            ("shl.b32 gi, %s, 16;", "wl", "ql", "yl"),
            ("and.b32 gi, %s, 0xFFFF0000;", "wh", "qh", "yh"),
        ):
            if packed_w:
                s += [unpack % op("w" + h, k), "mov.b32 wf, gi;"]
                w = "wf"
            else:
                w = op(w + h, k)
            s += [unpack % x, "mov.b32 xl, gi;"]
            s += [
                "mul.rn.f32 %s, xl, %s;" % (y, r),
                "mul.rn.f32 %s, %s, %s;" % (y, y, w),
            ]
            s += [unpack % g, "mov.b32 ga, gi;"] + _expf_scalar("ga")
            s += [
                "add.rn.f32 df, ef, 0f3F800000;",
                "div.rn.f32 %s, 0f3F800000, df;" % q,
            ]
            s += ["mul.rn.f32 %s, %s, %s;" % (q, y, q)]
        s += ["cvt.rn.bf16x2.f32 %s, qh, ql;" % out]
    s += ["DONE_${:uid}:"]
    return _asm(s)


def _sigmoid_ptx():
    # sigmoid(g) = div.rn(1, 1 + expf(-g)) in fp32 for _gate's pairs, the
    # same steps (_gate is this and _combine in one block, after the row
    # sums). Outputs $0..$3 low a, $4..$7 high a, $8..$11 low b, $12..$15
    # high b (one per element); inputs per element: gate pair a, gate pair b,
    # the row's packed |gate| maximum. The fast path runs for every gate
    # without a branch, so it shares a basic block with the row sums and
    # their shuffles, and only _combine's multiplies wait for rstd; when a
    # gate of the call has |g| >= 87, the whole call runs again as
    # libdevice's expf and div.rn.
    P = _FWD_PAIRS

    def out(lohi, h, k):
        return "$%d" % ((("ab".index(h)) * 2 + lohi) * P + k)

    def op(name, k):
        return "$%d" % (4 * P + ["ga", "gb", "m"].index(name) * P + k)

    s = [
        ".reg .pred p;",
        ".reg .b64 gx, t, j, nf, rr, ee, nd, rc, er, q;",
        ".reg .b64 %s;" % ", ".join(_FWD_CONSTS),
        ".reg .f32 ga, ra, rb, ea, eb, ta, jf, nff, rf, ef, scf, df;",
        ".reg .b32 u, v, ja, jb, ji, gi, m, mh;",
    ]
    s += ["mov.b64 %s, {0f%s, 0f%s};" % (n, v, v) for n, v in _FWD_CONSTS.items()]
    elems = [(h, k) for h in "ab" for k in range(P)]
    for h, k in elems:
        g = op("g" + h, k)
        s += [
            "shl.b32 u, %s, 16;" % g,
            "and.b32 v, %s, 0xFFFF0000;" % g,
            "mov.b64 gx, {u, v};",
            "fma.rn.f32x2 t, gx, NC1, HALF;",
            "fma.rm.f32x2 j, t, C252, MAGIC;",
            "sub.rn.f32x2 nf, K, j;",
            "fma.rn.f32x2 rr, gx, NL2E, nf;",
            "fma.rn.f32x2 rr, gx, NL2ELO, rr;",
            "mov.b64 {ra, rb}, rr;",
            "ex2.approx.ftz.f32 ea, ra;",
            "ex2.approx.ftz.f32 eb, rb;",
            "mov.b64 {ja, jb}, j;",
            "mov.b32 u, ea;",
            "mov.b32 v, eb;",
            "mad.lo.u32 u, ja, 8388608, u;",
            "mad.lo.u32 v, jb, 8388608, v;",
            "mov.b64 ee, {u, v};",
            "sub.rn.f32x2 nd, NEG1, ee;",
            "mov.b64 {ra, rb}, nd;",
            "neg.f32 ra, ra;",
            "neg.f32 rb, rb;",
            "rcp.approx.ftz.f32 ra, ra;",
            "rcp.approx.ftz.f32 rb, rb;",
            "mov.b64 rc, {ra, rb};",
            "fma.rn.f32x2 er, nd, rc, ONE;",
            "fma.rn.f32x2 q, rc, er, rc;",
            "mov.b64 {%s, %s}, q;" % (out(0, h, k), out(1, h, k)),
        ]
    s += ["max.u16x2 m, %s, %s;" % (op("m", 0), op("m", 1))]
    for k in range(2, P):
        s += ["max.u16x2 m, m, %s;" % op("m", k)]
    s += [
        "shr.u32 mh, m, 16;",
        "and.b32 m, m, 0xFFFF;",
        "max.u32 m, m, mh;",
        "setp.lt.u32 p, m, 0x42AE;",
        "@p bra DONE_${:uid};",
    ]
    for h, k in elems:
        g = op("g" + h, k)
        for lohi, unpack in (
            (0, "shl.b32 gi, %s, 16;"),
            (1, "and.b32 gi, %s, 0xFFFF0000;"),
        ):
            s += [unpack % g, "mov.b32 ga, gi;"] + _expf_scalar("ga")
            s += [
                "add.rn.f32 df, ef, 0f3F800000;",
                "div.rn.f32 %s, 0f3F800000, df;" % out(lohi, h, k),
            ]
    s += ["DONE_${:uid}:"]
    return _asm(s)


def _combine_ptx():
    # bf16(((x * rstd) * w) * q) for a thread's pairs, q the gate's sigmoid.
    # Outputs $0..$3 (half a), $4..$7 (half b): bf16 pairs; inputs per
    # element: x pair a, x pair b, rstd, the weight's bf16 pairs a and b,
    # then q low a, high a, low b, high b.
    P = _FWD_PAIRS
    names = ["xa", "xb", "r", "wa", "wb", "qla", "qha", "qlb", "qhb"]

    def op(name, k):
        return "$%d" % (2 * P + names.index(name) * P + k)

    s = [".reg .b64 x2, r2, w2, y, q2, o;", ".reg .b32 u, v;", ".reg .f32 ol, oh;"]
    for h in "ab":
        for k in range(P):
            x, w, r = op("x" + h, k), op("w" + h, k), op("r", k)
            s += [
                "shl.b32 u, %s, 16;" % x,
                "and.b32 v, %s, 0xFFFF0000;" % x,
                "mov.b64 x2, {u, v};",
                "mov.b64 r2, {%s, %s};" % (r, r),
                "shl.b32 u, %s, 16;" % w,
                "and.b32 v, %s, 0xFFFF0000;" % w,
                "mov.b64 w2, {u, v};",
                "mul.rn.f32x2 y, x2, r2;",
                "mul.rn.f32x2 y, y, w2;",
                "mov.b64 q2, {%s, %s};" % (op("ql" + h, k), op("qh" + h, k)),
                "mul.rn.f32x2 o, y, q2;",
                "mov.b64 {ol, oh}, o;",
                "cvt.rn.bf16x2.f32 $%d, oh, ol;" % ((0 if h == "a" else P) + k),
            ]
    return _asm(s)


# Each direction's PTX and constraint strings are one constexpr tuple: Triton
# compares every global a kernel uses on each launch, about 0.7 us of host
# time apiece. Every output of these multi-step blocks is early-clobber (=&):
# a block writes some outputs before it reads its last inputs (_gate writes
# element k's pair before reading element k + 1's), and a plain output may
# share a register with an input still to be read.
_FWD_ASM = tl.constexpr(
    (
        _row_sums_ptx(),
        ",".join(["=&r"] * 4 + ["r"] * 16),
        _gate_ptx(False),
        ",".join(["=&r"] * 8 + ["r"] * 16 + ["f"] * 20 + ["r"] * 4),
        _gate_ptx(True),
        ",".join(["=&r"] * 8 + ["r"] * 16 + ["f"] * 4 + ["r"] * 12),
        _sigmoid_ptx(),
        ",".join(["=&f"] * 16 + ["r"] * 12),
        _combine_ptx(),
        ",".join(["=&r"] * 8 + ["r"] * 8 + ["f"] * 4 + ["r"] * 8 + ["f"] * 16),
    )
)


@triton.jit
def _row_sums(xa0, xa1, xb0, xb1, ga0, ga1, gb0, gb1):
    return tl.inline_asm_elementwise(
        _FWD_ASM[0],
        _FWD_ASM[1],
        [xa0, xa1, xb0, xb1, ga0, ga1, gb0, gb1],
        dtype=(tl.float32, tl.int32),
        is_pure=True,
        pack=2,
    )


@triton.jit
def _gate(xa, ga, xb, gb, r, wla, wha, wlb, whb, gmax):
    # _FWD_PAIRS (4) pairs of each half per call
    return tl.inline_asm_elementwise(
        _FWD_ASM[2],
        _FWD_ASM[3],
        [xa, ga, xb, gb, r, wla, wha, wlb, whb, gmax],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _gate_packed_w(xa, ga, xb, gb, r, wa, wb, gmax):
    # _gate with the weight as bf16 pairs
    return tl.inline_asm_elementwise(
        _FWD_ASM[4],
        _FWD_ASM[5],
        [xa, ga, xb, gb, r, wa, wb, gmax],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _sigmoid(ga, gb, gmax):
    return tl.inline_asm_elementwise(
        _FWD_ASM[6],
        _FWD_ASM[7],
        [ga, gb, gmax],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _combine(xa, xb, r, wa, wb, qla, qha, qlb, qhb):
    return tl.inline_asm_elementwise(
        _FWD_ASM[8],
        _FWD_ASM[9],
        [xa, xb, r, wa, wb, qla, qha, qlb, qhb],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _forward_kernel(
    X,
    G,
    W,
    OUT,
    RSTD,
    eps,
    M,
    EVEN: tl.constexpr,
    OFF32: tl.constexpr,
    SPLIT: tl.constexpr,
    EVICT: tl.constexpr,
):
    # 8 rows per program, rows as 64 int32 (bf16 pairs). SPLIT (bf16 weight
    # only): the gate's sigmoid by _sigmoid before the row sums' shuffles, the
    # rest by _combine after; else all of it by _gate after. EVICT: the cache
    # eviction policy of x's and the gate's loads.
    # _FWD_ROWS, as a literal: Triton checks every global a kernel reads on
    # each launch
    BM: tl.constexpr = 8
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    pc = _pair_cols()
    L: tl.constexpr = pc.shape[0]
    shape: tl.constexpr = [BM, L, 2]
    wc = pc[None, :, :]
    PACKED_W: tl.constexpr = W.dtype.element_ty == tl.bfloat16
    if PACKED_W:
        # the weight's bf16 pairs, widened in the asm
        W2 = W.to(tl.pointer_type(tl.int32))
        wpa = tl.load(W2 + wc)
        wpb = tl.load(W2 + wc + P // 2)
    else:
        wla = tl.load(W + 2 * wc)
        wha = tl.load(W + 2 * wc + 1)
        wlb = tl.load(W + 2 * wc + N // 2)
        whb = tl.load(W + 2 * wc + N // 2 + 1)
    if OFF32:
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
    else:
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < M
    m3 = rmask[:, None, None]
    offs = rows[:, None, None] * P + pc[None, :, :]
    X2 = X.to(tl.pointer_type(tl.int32))
    G2 = G.to(tl.pointer_type(tl.int32))
    O2 = OUT.to(tl.pointer_type(tl.int32))
    if EVEN:
        xa = tl.load(X2 + offs, eviction_policy=EVICT)
        xb = tl.load(X2 + offs + P // 2, eviction_policy=EVICT)
        ga = tl.load(G2 + offs, eviction_policy=EVICT)
        gb = tl.load(G2 + offs + P // 2, eviction_policy=EVICT)
    else:
        xa = tl.load(X2 + offs, mask=m3, other=0, eviction_policy=EVICT)
        xb = tl.load(X2 + offs + P // 2, mask=m3, other=0, eviction_policy=EVICT)
        ga = tl.load(G2 + offs, mask=m3, other=0, eviction_policy=EVICT)
        gb = tl.load(G2 + offs + P // 2, mask=m3, other=0, eviction_policy=EVICT)
    xa0, xa1 = tl.split(xa)
    xb0, xb1 = tl.split(xb)
    ga0, ga1 = tl.split(ga)
    gb0, gb1 = tl.split(gb)
    s, gmax = _row_sums(xa0, xa1, xb0, xb1, ga0, ga1, gb0, gb1)
    gmax = tl.broadcast_to(gmax[:, :, None], shape)
    if SPLIT:
        qla, qha, qlb, qhb = _sigmoid(ga, gb, gmax)
    # the lanes' halving tree (tl.sum's butterfly); _over_v is div.rn(s, 128)
    rstd = rsqrt_approx_ftz(_over_v(tl.sum(s, axis=1, keep_dims=True)) + eps)
    # each row's first lane stores its rstd from the sum's layout (tl.store
    # would move it to another layout through shared memory and a barrier)
    lane = tl.arange(0, L)[None, :]
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; @p st.global.b32 [$1], $2; mov.b32 $0, 0; }",
        "=r,l,r,r",
        [
            RSTD + rows[:, None] + lane * 0,
            tl.broadcast_to(rstd, [BM, L]),
            ((lane == 0) & rmask[:, None]).to(tl.int32),
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    r = tl.broadcast_to(rstd[:, :, None], shape)
    if SPLIT:
        wa = tl.broadcast_to(wpa, shape)
        wb = tl.broadcast_to(wpb, shape)
        oa, ob = _combine(xa, xb, r, wa, wb, qla, qha, qlb, qhb)
    elif PACKED_W:
        wa = tl.broadcast_to(wpa, shape)
        wb = tl.broadcast_to(wpb, shape)
        oa, ob = _gate_packed_w(xa, ga, xb, gb, r, wa, wb, gmax)
    else:
        oa, ob = _gate(
            xa,
            ga,
            xb,
            gb,
            r,
            tl.broadcast_to(wla, shape),
            tl.broadcast_to(wha, shape),
            tl.broadcast_to(wlb, shape),
            tl.broadcast_to(whb, shape),
            gmax,
        )
    if EVEN:
        tl.store(O2 + offs, oa)
        tl.store(O2 + offs + P // 2, ob)
    else:
        tl.store(O2 + offs, oa, mask=m3)
        tl.store(O2 + offs + P // 2, ob, mask=m3)


@triton.jit
def _rows8_sum(t, N: tl.constexpr):
    # [8, N] -> [N]: ((r0 + r1) + r2) + ... + r7
    u = tl.permute(tl.reshape(t, [2, 2, 2, N]), (3, 0, 1, 2))
    c0, c1 = tl.split(u)
    b00, b01 = tl.split(c0)
    b10, b11 = tl.split(c1)
    r0, r4 = tl.split(b00)
    r2, r6 = tl.split(b01)
    r1, r5 = tl.split(b10)
    r3, r7 = tl.split(b11)
    return ((((((r0 + r1) + r2) + r3) + r4) + r5) + r6) + r7


# The backward's PTX: per call one lane of two rows (elements 0 and 1, the
# halves of every packed op) and its 8 columns in order: x, gate and dy pairs
# 0..3 (bf16 pairs of columns 4 c + 2 j and + 1 in half a, then in half b),
# w 0..7 (fp32).


def _unpack_rows(dst, a, b, lo):
    # dst (f32x2) = the low (or high) bf16 of pair registers a, b as fp32
    op = "shl.b32 %s, %s, 16;" if lo else "and.b32 %s, %s, 0xFFFF0000;"
    return [op % ("u", a), op % ("v", b), "mov.b64 %s, {u, v};" % dst]


def _sigmoid_fast(G, S):
    # S = div.rn(1, 1 + expf(-G)) for |G| < 87, the forward's steps
    return [
        "fma.rn.f32x2 t, %s, NC1, HALF;" % G,
        "fma.rm.f32x2 j, t, C252, MAGIC;",
        "sub.rn.f32x2 nf, K, j;",
        "fma.rn.f32x2 rr, %s, NL2E, nf;" % G,
        "fma.rn.f32x2 rr, %s, NL2ELO, rr;" % G,
        "mov.b64 {ra, rb}, rr;",
        "ex2.approx.ftz.f32 ea, ra;",
        "ex2.approx.ftz.f32 eb, rb;",
        "mov.b64 {ja, jb}, j;",
        "mov.b32 u, ea;",
        "mov.b32 v, eb;",
        "mad.lo.u32 u, ja, 8388608, u;",
        "mad.lo.u32 v, jb, 8388608, v;",
        "mov.b64 ee, {u, v};",
        "sub.rn.f32x2 nd, NEG1, ee;",
        "mov.b64 {ra, rb}, nd;",
        "neg.f32 ra, ra;",
        "neg.f32 rb, rb;",
        "rcp.approx.ftz.f32 ra, ra;",
        "rcp.approx.ftz.f32 rb, rb;",
        "mov.b64 rc, {ra, rb};",
        "fma.rn.f32x2 er, nd, rc, ONE;",
        "fma.rn.f32x2 %s, rc, er, rc;" % S,
    ]


def _sigmoid_full(G, S):
    # libdevice's expf (with .sat) and div.rn, per element
    s = ["mov.b64 {ga, gb}, %s;" % G]
    for g, q in (("ga", "qa"), ("gb", "qb")):
        s += _expf_scalar(g)
        s += ["add.rn.f32 df, ef, 0f3F800000;", "div.rn.f32 %s, 0f3F800000, df;" % q]
    return s + ["mov.b64 %s, {qa, qb};" % S]


def _operands(outs, ins):
    # $ names of two-element (pack=2) outputs, then inputs
    def o(name, p):
        return "$%d" % (2 * outs.index(name) + p)

    def i(name, p):
        return "$%d" % (2 * len(outs) + 2 * ins.index(name) + p)

    return o, i


_BWD_GATE_OUTS = ["s"] + ["gg%d" % k for k in range(4)] + ["dn%d" % e for e in range(8)]
_BWD_GATE_INS = (
    ["x%d" % k for k in range(4)]
    + ["g%d" % k for k in range(4)]
    + ["dy%d" % k for k in range(4)]
    + ["r"]
    + ["w%d" % e for e in range(8)]
)


def _bwd_gate_ptx():
    # Outputs: the row dot's lane chain, s = fma(xh, wdy, s) over the 8
    # columns; grad_gate's bf16 pairs, bf16(((dy * (xh * w)) * (1 - S)) * S);
    # dn = dy * S per column. S is the sigmoid of the gate, xh = x * rstd,
    # wdy = dn * w.
    o, i = _operands(_BWD_GATE_OUTS, _BWD_GATE_INS)
    s = [
        ".reg .pred p;",
        ".reg .b64 X, G, D, R, W, xh, S, dn, xw, ds, om, gg, wdy, ch, GL;",
        ".reg .b64 t, j, nf, rr, ee, nd, rc, er;",
        ".reg .b64 %s;" % ", ".join(_FWD_CONSTS),
        ".reg .f32 ga, gb, ea, eb, ra, rb, qa, qb, ta, jf, nff, rf, ef, scf, df;",
        ".reg .f32 l0, l1, h0, h1;",
        ".reg .b32 u, v, ja, jb, ji, m, a;",
    ]
    for n, (k, p) in enumerate((k, p) for k in range(4) for p in range(2)):
        s += ["and.b32 a, %s, 0x7FFF7FFF;" % i("g%d" % k, p)]
        s += ["mov.b32 m, a;"] if n == 0 else ["max.u16x2 m, m, a;"]
    # every |g| < 87 (bf16 0x42AE; inf and NaN are above it): the fast path
    s += ["shr.u32 u, m, 16;", "and.b32 m, m, 0xFFFF;", "max.u32 m, m, u;"]
    s += ["setp.lt.u32 p, m, 0x42AE;"]
    s += ["mov.b64 %s, {0f%s, 0f%s};" % (n, v, v) for n, v in _FWD_CONSTS.items()]
    s += ["mov.b64 R, {%s, %s};" % (i("r", 0), i("r", 1)), "@!p bra SLOW_${:uid};"]

    def path(full):
        b = ["mov.b64 ch, 0;"]
        for k in range(4):
            for lo in (True, False):
                e = 2 * k + (0 if lo else 1)
                b += _unpack_rows("X", i("x%d" % k, 0), i("x%d" % k, 1), lo)
                b += _unpack_rows("G", i("g%d" % k, 0), i("g%d" % k, 1), lo)
                b += _unpack_rows("D", i("dy%d" % k, 0), i("dy%d" % k, 1), lo)
                b += ["mov.b64 W, {%s, %s};" % (i("w%d" % e, 0), i("w%d" % e, 1))]
                b += ["mul.rn.f32x2 xh, X, R;"]
                b += _sigmoid_full("G", "S") if full else _sigmoid_fast("G", "S")
                b += [
                    "mul.rn.f32x2 dn, D, S;",
                    "mul.rn.f32x2 xw, xh, W;",
                    "mul.rn.f32x2 ds, D, xw;",
                    "sub.rn.f32x2 om, ONE, S;",
                    "mul.rn.f32x2 gg, ds, om;",
                    "mul.rn.f32x2 gg, gg, S;",
                    "mul.rn.f32x2 wdy, dn, W;",
                    "fma.rn.f32x2 ch, xh, wdy, ch;",
                    "mov.b64 {%s, %s}, dn;" % (o("dn%d" % e, 0), o("dn%d" % e, 1)),
                ]
                if lo:
                    b += ["mov.b64 GL, gg;"]
                else:
                    b += ["mov.b64 {l0, l1}, GL;", "mov.b64 {h0, h1}, gg;"]
                    b += ["cvt.rn.bf16x2.f32 %s, h0, l0;" % o("gg%d" % k, 0)]
                    b += ["cvt.rn.bf16x2.f32 %s, h1, l1;" % o("gg%d" % k, 1)]
        return b + ["mov.b64 {%s, %s}, ch;" % (o("s", 0), o("s", 1))]

    # else the whole call with libdevice's expf and div.rn
    s += path(False) + ["bra DONE_${:uid};", "SLOW_${:uid}:"]
    s += path(True) + ["DONE_${:uid}:"]
    return _asm(s)


_BWD_INPUT_OUTS = ["dx%d" % k for k in range(4)] + ["acc%d" % e for e in range(8)]
_BWD_INPUT_INS = (
    ["x%d" % k for k in range(4)]
    + ["dn%d" % e for e in range(8)]
    + ["r", "mean"]
    + ["w%d" % e for e in range(8)]
    + ["acc%d" % e for e in range(8)]
)


def _bwd_input_ptx():
    # Outputs: grad_x's bf16 pairs, bf16(fma(-xh, mean, wdy) * rstd), and the
    # weight gradient's row-slot sums, acc = fma(dn, xh, acc), per column.
    o, i = _operands(_BWD_INPUT_OUTS, _BWD_INPUT_INS)
    s = [
        ".reg .b64 X, R, NM, W, DN, xh, wdy, dx, A, DL;",
        ".reg .f32 ma, mb, l0, l1, h0, h1;",
        ".reg .b32 u, v;",
        "mov.b64 R, {%s, %s};" % (i("r", 0), i("r", 1)),
        "neg.f32 ma, %s;" % i("mean", 0),
        "neg.f32 mb, %s;" % i("mean", 1),
        "mov.b64 NM, {ma, mb};",
    ]
    for k in range(4):
        for lo in (True, False):
            e = 2 * k + (0 if lo else 1)
            s += _unpack_rows("X", i("x%d" % k, 0), i("x%d" % k, 1), lo)
            s += [
                "mov.b64 W, {%s, %s};" % (i("w%d" % e, 0), i("w%d" % e, 1)),
                "mov.b64 DN, {%s, %s};" % (i("dn%d" % e, 0), i("dn%d" % e, 1)),
                "mov.b64 A, {%s, %s};" % (i("acc%d" % e, 0), i("acc%d" % e, 1)),
                "mul.rn.f32x2 xh, X, R;",
                "mul.rn.f32x2 wdy, DN, W;",
                # fma(-xh, mean, wdy) == fma(xh, -mean, wdy)
                "fma.rn.f32x2 dx, xh, NM, wdy;",
                "mul.rn.f32x2 dx, dx, R;",
                "fma.rn.f32x2 A, DN, xh, A;",
                "mov.b64 {%s, %s}, A;" % (o("acc%d" % e, 0), o("acc%d" % e, 1)),
            ]
            if lo:
                s += ["mov.b64 DL, dx;"]
            else:
                s += ["mov.b64 {l0, l1}, DL;", "mov.b64 {h0, h1}, dx;"]
                s += ["cvt.rn.bf16x2.f32 %s, h0, l0;" % o("dx%d" % k, 0)]
                s += ["cvt.rn.bf16x2.f32 %s, h1, l1;" % o("dx%d" % k, 1)]
    return _asm(s)


def _pairs(constraints):
    # one constraint per element of each pack=2 operand
    return ",".join(c for c in constraints for _ in range(2))


# Outputs early-clobber, as _FWD_ASM's: _bwd_input writes each column's
# weight-gradient sum and grad_x pair before it reads the next column's inputs.
_BWD_ASM = tl.constexpr(
    (
        _bwd_gate_ptx(),
        _pairs(["=&f"] + ["=&r"] * 4 + ["=&f"] * 8 + ["r"] * 12 + ["f"] * 9),
        _bwd_input_ptx(),
        _pairs(["=&r"] * 4 + ["=&f"] * 8 + ["r"] * 4 + ["f"] * 26),
        # One thread of the program asks L2 for nbytes at ptr (16-byte
        # aligned, a multiple of 16 bytes), without waiting; no registers
        # hold the data (silu_gated_rmsnorm's).
        "{ .reg .pred p; .reg .b32 t; mov.u32 t, %tid.x; setp.eq.u32 p, t, 0; "
        "@p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }",
    )
)


@triton.jit
def _prefetch_l2(ptr, nbytes):
    return tl.inline_asm_elementwise(
        _BWD_ASM[4], "=r,l,r", [ptr, nbytes], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _bwd_gate(args):
    return tl.inline_asm_elementwise(
        _BWD_ASM[0],
        _BWD_ASM[1],
        args,
        dtype=(tl.float32,) + (tl.int32,) * 4 + (tl.float32,) * 8,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _bwd_input(args):
    return tl.inline_asm_elementwise(
        _BWD_ASM[2],
        _BWD_ASM[3],
        args,
        dtype=(tl.int32,) * 4 + (tl.float32,) * 8,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _backward_kernel(
    X,
    G,
    W,
    DY,
    RSTD,
    DX,
    DG,
    PART,
    M,
    NPROG,
    EVEN: tl.constexpr,
    OFF32: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    # Program b is native's backward block b (see the module docstring); a
    # row's slot is its index in its tile. Every asm operand is in the bf16
    # pairs' layout split by pair ([8 rows, 16 lanes]), which keeps tl.sum's
    # halving tree over the lanes.
    BM: tl.constexpr = 8
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    pid = tl.program_id(0)
    pc = _pair_cols()
    L: tl.constexpr = pc.shape[0]
    sh: tl.constexpr = [BM, L, 2]
    wc = pc[None, :, :]
    if W.dtype.element_ty == tl.bfloat16:
        W2 = W.to(tl.pointer_type(tl.int32))
        wa0, wa1 = tl.split(tl.broadcast_to(tl.load(W2 + wc), sh))
        wb0, wb1 = tl.split(tl.broadcast_to(tl.load(W2 + wc + P // 2), sh))
        w0 = (wa0 << 16).to(tl.float32, bitcast=True)
        w1 = (wa0 & -65536).to(tl.float32, bitcast=True)
        w2 = (wa1 << 16).to(tl.float32, bitcast=True)
        w3 = (wa1 & -65536).to(tl.float32, bitcast=True)
        w4 = (wb0 << 16).to(tl.float32, bitcast=True)
        w5 = (wb0 & -65536).to(tl.float32, bitcast=True)
        w6 = (wb1 << 16).to(tl.float32, bitcast=True)
        w7 = (wb1 & -65536).to(tl.float32, bitcast=True)
    else:
        w0, w2 = tl.split(tl.broadcast_to(tl.load(W + 2 * wc), sh))
        w1, w3 = tl.split(tl.broadcast_to(tl.load(W + 2 * wc + 1), sh))
        w4, w6 = tl.split(tl.broadcast_to(tl.load(W + 2 * wc + N // 2), sh))
        w5, w7 = tl.split(tl.broadcast_to(tl.load(W + 2 * wc + N // 2 + 1), sh))
    a0 = tl.zeros([BM, L], tl.float32)
    a1 = a0
    a2 = a0
    a3 = a0
    a4 = a0
    a5 = a0
    a6 = a0
    a7 = a0
    X2 = X.to(tl.pointer_type(tl.int32))
    G2 = G.to(tl.pointer_type(tl.int32))
    D2 = DY.to(tl.pointer_type(tl.int32))
    DX2 = DX.to(tl.pointer_type(tl.int32))
    DG2 = DG.to(tl.pointer_type(tl.int32))
    for t in range(pid, tl.cdiv(M, BM), NPROG):
        # L2 prefetch of the program's next tile (whole tiles only)
        if PREFETCH:
            if (t + NPROG + 1) * BM <= M:
                nxt = (t + NPROG).to(tl.int64) * (BM * N)
                _prefetch_l2(X + nxt, BM * N * 2)
                _prefetch_l2(G + nxt, BM * N * 2)
                _prefetch_l2(DY + nxt, BM * N * 2)
        if OFF32:
            rows = t * BM + tl.arange(0, BM)
        else:
            rows = t.to(tl.int64) * BM + tl.arange(0, BM)
        m3 = (rows < M)[:, None, None]
        offs = rows[:, None, None] * P + pc[None, :, :]
        rp = RSTD + rows[:, None, None] + pc[None, :, :] * 0
        if EVEN:
            xa = tl.load(X2 + offs)
            xb = tl.load(X2 + offs + P // 2)
            ga = tl.load(G2 + offs)
            gb = tl.load(G2 + offs + P // 2)
            da = tl.load(D2 + offs)
            db = tl.load(D2 + offs + P // 2)
            r, _ = tl.split(tl.load(rp))
        else:
            # Rows past M add fma(0, 0, acc) == acc to the row slots (acc
            # starts at +0 and stays off -0).
            xa = tl.load(X2 + offs, mask=m3, other=0)
            xb = tl.load(X2 + offs + P // 2, mask=m3, other=0)
            ga = tl.load(G2 + offs, mask=m3, other=0)
            gb = tl.load(G2 + offs + P // 2, mask=m3, other=0)
            da = tl.load(D2 + offs, mask=m3, other=0)
            db = tl.load(D2 + offs + P // 2, mask=m3, other=0)
            r, _ = tl.split(tl.load(rp, mask=m3, other=0.0))
        x0, x1 = tl.split(xa)
        x2, x3 = tl.split(xb)
        g0, g1 = tl.split(ga)
        g2, g3 = tl.split(gb)
        d0, d1 = tl.split(da)
        d2, d3 = tl.split(db)
        s, gg0, gg1, gg2, gg3, n0, n1, n2, n3, n4, n5, n6, n7 = _bwd_gate(
            [x0, x1, x2, x3, g0, g1, g2, g3, d0, d1, d2, d3, r]
            + [w0, w1, w2, w3, w4, w5, w6, w7]
        )
        if EVEN:
            tl.store(DG2 + offs, tl.join(gg0, gg1))
            tl.store(DG2 + offs + P // 2, tl.join(gg2, gg3))
        else:
            tl.store(DG2 + offs, tl.join(gg0, gg1), mask=m3)
            tl.store(DG2 + offs + P // 2, tl.join(gg2, gg3), mask=m3)
        # the lanes' halving tree (tl.sum's butterfly), then div.rn(., 128)
        mean = _over_v(tl.sum(s, axis=1, keep_dims=True))
        dx0, dx1, dx2, dx3, a0, a1, a2, a3, a4, a5, a6, a7 = _bwd_input(
            [x0, x1, x2, x3, n0, n1, n2, n3, n4, n5, n6, n7, r]
            + [tl.broadcast_to(mean, [BM, L])]
            + [w0, w1, w2, w3, w4, w5, w6, w7, a0, a1, a2, a3, a4, a5, a6, a7]
        )
        if EVEN:
            tl.store(DX2 + offs, tl.join(dx0, dx1))
            tl.store(DX2 + offs + P // 2, tl.join(dx2, dx3))
        else:
            tl.store(DX2 + offs, tl.join(dx0, dx1), mask=m3)
            tl.store(DX2 + offs + P // 2, tl.join(dx2, dx3), mask=m3)
    # [BM, 64] per half, column 4 c + e (tl.join stacks as the minor dim)
    acc0 = tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), [BM, N // 2])
    acc1 = tl.reshape(tl.join(tl.join(a4, a6), tl.join(a5, a7)), [BM, N // 2])
    p0 = _rows8_sum(acc0, N // 2)
    p1 = _rows8_sum(acc1, N // 2)
    c = tl.arange(0, N // 2)
    tl.store(PART + pid.to(tl.int64) * N + c, p0)
    tl.store(PART + pid.to(tl.int64) * N + N // 2 + c, p1)


# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own.
_LAUNCH = dict(enable_fp_fusion=False)

# Each kernel compiled for 16-byte aligned tensors, by kernel, device, the
# tensors' dtypes, Triton's specialization of each integer argument (1, a
# multiple of 16, 64-bit), the constexprs and the launch options.
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _launch(kernel, grid, tensors, scalars, constexprs, num_warps, maxnreg=None):
    """``kernel[(grid,)](*tensors, *scalars, *constexprs)`` on the current
    stream; ``scalars`` are the ints and floats between the tensors and the
    constexprs in ``kernel``'s signature.

    A ``JITFunction`` launch specializes its arguments on every call, about
    20 us of host time per launch here, several times the forward's kernel
    time at RL's token counts. The launch after the first with the same
    specialization is the compiled kernel's, as ``JITFunction.run`` does after
    its lookup, with the tensors' addresses as integers (which Triton's
    launcher takes as they are).
    """
    device = torch.cuda.current_device()
    addresses = [t.data_ptr() for t in tensors]
    aligned = all(a % 16 == 0 for a in addresses)
    key = (
        kernel,
        device,
        *(t.dtype for t in tensors),
        *((s == 1, s % 16 == 0, s >= 2**31) if type(s) is int else 0 for s in scalars),
        *constexprs,
        num_warps,
        maxnreg,
    )
    compiled = _COMPILED.get(key) if aligned else None
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        launched = kernel[(grid,)](
            *tensors,
            *scalars,
            *constexprs,
            num_warps=num_warps,
            maxnreg=maxnreg,
            **_LAUNCH,
        )
        if aligned:
            _COMPILED[key] = launched
        return
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # private to Triton; a public low-overhead launch API in Triton would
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
        *addresses,
        *scalars,
        *constexprs,
    )


def _rows(t):
    """``t`` as the kernels read it: contiguous, and 4-byte aligned for the
    loads of bf16 pairs as int32 (a copy otherwise)."""
    t = t.contiguous()
    return t if t.data_ptr() % 4 == 0 else t.clone()


@functools.cache
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def covers(x_THV, gate_THV, weight_V) -> bool:
    """Whether these kernels take the inputs: bf16 x and gate of one shape
    [T, H, 128] with at least one row, x contiguous, and
    a bf16 or fp32 weight [128]. Native's bits for other x layouts aren't
    checked."""
    return (
        x_THV.dtype == torch.bfloat16
        and gate_THV.dtype == torch.bfloat16
        and weight_V.dtype in (torch.bfloat16, torch.float32)
        and x_THV.dim() == 3
        and x_THV.shape == gate_THV.shape
        and x_THV.shape[-1] == V
        and tuple(weight_V.shape) == (V,)
        and x_THV.numel() > 0
        and x_THV.is_contiguous()
    )


def _forward_config(num_rows, packed_w):
    """The forward's launch for ``num_rows`` rows: (warps, maxnreg, SPLIT,
    eviction policy of x's and the gate's loads). None of it changes the
    bits.

    Tuned at the models' H (96) by CUPTI kernel time at 16 to 8192 tokens
    (inference, L2 flushed) and by event time after an L2 flush and after
    GEMMs at 1k to 256k tokens:
    - x and the gate are read once: evicting them first keeps the output in
      L2, 0.4-1.5 us less from 1k to 6k tokens. From 2**20 rows (~11k tokens),
      where it no longer fits, it cost 1-2%, so the loads take no hint there.
    - SPLIT from 4096 rows (~43 tokens): 1-4% less from 256 to 5k tokens; at
      16 tokens (one program per SM or fewer) 0.08 us more.
    - From 2**19 rows (~5.5k tokens), a warp per program (4 rows per thread,
      75 registers): more of a warp's loads in flight, 0-3% less than 2 warps
      at 8k to 256k tokens.
    An fp32 weight (no model's) keeps 2 warps, 56 registers and no hint.
    """
    if not packed_w:
        return 2, 56, False, ""
    if num_rows < 4096:
        return 2, None, False, "evict_first"
    if num_rows < 2**19:
        return 2, None, True, "evict_first"
    return 1, None, False, "evict_first" if num_rows < 2**20 else ""


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    # The kernels take the tensors as [M, V] rows (M = T * H); no views, each
    # about 0.75 us of host time.
    x_THV = _rows(x_THV)
    gate_THV = _rows(gate_THV)
    weight_V = _rows(weight_V)
    num_rows = x_THV.numel() // V
    out_THV = torch.empty_like(x_THV)
    rstd_M = torch.empty(num_rows, device=x_THV.device, dtype=torch.float32)
    # Rows don't interact in the forward.
    warps, maxnreg, split, evict = _forward_config(
        num_rows, weight_V.dtype == torch.bfloat16
    )
    grid = -(-num_rows // _FWD_ROWS)
    _launch(
        _forward_kernel,
        grid,
        (x_THV, gate_THV, weight_V, out_THV, rstd_M),
        (eps, num_rows),
        # EVEN, OFF32, SPLIT, EVICT
        (num_rows % _FWD_ROWS == 0, grid * _FWD_ROWS * (V // 2) < 2**31, split, evict),
        warps,
        maxnreg,
    )
    return out_THV, rstd_M


def backward(grad_THV, x_THV, gate_THV, weight_V, rstd_M):
    """``x``'s, the gate's and the weight's gradients."""
    # [M, V] rows, as in forward
    x_THV = _rows(x_THV)
    gate_THV = _rows(gate_THV)
    grad_THV = _rows(grad_THV)
    weight_V = _rows(weight_V)
    num_rows = x_THV.numel() // V
    device = x_THV.device
    grad_x_THV = torch.empty_like(x_THV)
    grad_gate_THV = torch.empty_like(x_THV)
    blocks = weight_grad_programs(num_rows, V, _sm_count(device.index))
    partial = torch.empty(blocks, V, device=device, dtype=torch.float32)
    # 2 warps per program (2 rows per thread), at most 144 registers (ptxas
    # takes 126, no spills): 8 programs per SM, so native's grid of 16 per SM
    # runs in two even waves, and each program asks L2 for its next tile
    # while it computes this one. At 1k to 256k tokens (H = 96) that took
    # 0.93x to 0.95x the time of one warp of 4 rows per thread (all 16
    # resident, 12 registers spilled) right after GEMMs, and 0.93x to 1.00x
    # after an L2 flush; ptxas's own choice of 96 registers (10 programs per
    # SM, waves of 10 and 6) was up to 6% slower after a flush.
    tiles = -(-num_rows // 8)
    # the L2 prefetch takes 16-byte aligned tiles
    prefetch = all(t.data_ptr() % 16 == 0 for t in (x_THV, gate_THV, grad_THV))
    _launch(
        _backward_kernel,
        blocks,
        (
            x_THV,
            gate_THV,
            weight_V,
            grad_THV,
            rstd_M,
            grad_x_THV,
            grad_gate_THV,
            partial,
        ),
        (num_rows, blocks),
        # EVEN, OFF32, PREFETCH
        (num_rows % 8 == 0, tiles * 8 * (V // 2) < 2**31, prefetch),
        2,
        144,
    )
    # In the weight's dtype: the kernel's store rounds the fp32 sum to it
    # (cvt.rn, as ATen's cast does), one launch less than a cast after it.
    grad_weight_V = torch.empty(V, device=device, dtype=weight_V.dtype)
    cols, threads = reduce_rows_layout(blocks, V)
    _launch(
        reduce_rows_kernel,
        V // cols,
        (partial, grad_weight_V),
        (blocks, V),
        (cols, threads),  # COLS, THREADS
        threads // 32,
    )
    return grad_x_THV, grad_gate_THV, grad_weight_V
