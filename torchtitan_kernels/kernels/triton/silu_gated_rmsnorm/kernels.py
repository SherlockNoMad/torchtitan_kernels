# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``silu_gated_rmsnorm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) casts ``x``, the weight and the gate to fp32, runs torch's
native CuTe-DSL RMSNorm (torch._native) on the fp32 rows with the fp32 weight,
multiplies by ATen's fp32 SiLU of the gate and casts back to bf16. In
backward it runs ATen's elementwise gradients of the cast, the product and the
SiLU, then that RMSNorm's input and weight gradients. These kernels do the
whole forward in one pass and the backward in one pass plus the weight
gradient's final sum, with every rounding native makes:

- RMSNorm rows of V = 128 fp32, in the fused kernel's order
  (``kernels/triton/rmsnorm_order.py``): 16-byte vectors (4 fp32), 16 lanes
  per row; lane ``c`` holds vectors ``c`` and ``c + 16`` (columns ``4 c + e``
  and ``64 + 4 c + e``), adds an fp32 fma chain over them, and the lanes
  combine by halving tree. ``rstd = rsqrt.approx.ftz(div.rn(s, V) + eps)``;
  ``y = (x * rstd) * w``.
- ATen's SiLU: ``g / (1 + exp(-g))`` with CUDA's ``expf`` and IEEE
  division. ``out = bf16(y * silu(g))``.
- Backward: ``dn = dy * silu(g)`` and ``ds = dy * y`` (the product's
  gradients); ATen's SiLU backward, with ``s = 1 / (1 + exp(-g))``,
  ``grad_gate = bf16((ds * s) * fma(g, 1 - s, 1))`` (nvcc contracts
  ``1 + g * (1 - s)``); the norm's input gradient over the same lanes,
  ``s = fma(x * rstd, dn * w, s)``, ``mean = div.rn(s, V)``,
  ``grad_x = bf16(fma(-(x * rstd), mean, dn * w) * rstd)``.
- Weight gradient: the fused kernel's (``rmsnorm_order``): a persistent grid
  of ``min(M, 16 * SMs)`` programs over the M = T * H rows; program ``b``
  walks 8-row tiles ``b``, ``b + programs``, ...; each of its 8 row slots
  accumulates ``fma(dn, x * rstd, acc)`` over its rows, and the slots add in
  order 0..7 into the program's partial. The partials add per column in
  ``reduce_rows_kernel``'s order (``_reduce_rows_kernel``, a copy that issues
  its loads 8 rows at a time); ``grad_weight`` is that, cast to the weight's
  dtype.

The gate is bf16, so its SiLU and sigmoid are functions of 16 bits, and the
shortcuts below are checked bit for bit on all 65536 of them: when every gate
of a thread's call is ``|g| < 87``, libdevice's ``expf`` steps without
``.sat`` (a no-op there), the exponent scale added to ``e``'s bits by one
integer multiply-add (``e`` and ``e * 2**n`` are normal there), and from
``r = rcp.approx(d)``, ``d = 1 + e``: the SiLU ``q = fma(r, fma(-d, q0, g),
q0)`` with ``q0 = r * g`` (one correction from ``r``), the sigmoid ``fma(r,
fma(-d, r, 1), r)`` (one Newton step); both are already ``div.rn``'s quotients
for every such gate. Otherwise the call runs libdevice's ``expf`` and
``div.rn``. The steps run negated (from ``rcp.approx(-d)``, giving ``-q``),
which keeps the sign of a zero gate's SiLU; the negations fold into the
products that use them. The arithmetic is packed two elements per f32x2
instruction: two rows of a column for the chains and the backward, a bf16 pair
of one row in the forward's gate. The backward runs the fast path first and
reruns the call's full path if a gate was out of its range; the forward checks
first (the gates' maxima come with the row sums).

Rows load as int32 pairs of bf16 (lane ``c`` holds pairs ``2 c + j`` of each
half, columns ``4 c + 2 j`` and ``+ 1``), and every inline-asm operand stays
in that layout split by pair, so ``tl.sum`` over the lanes is the halving
tree. A token-minor ``x`` is read in place by the forward (along the tokens,
then transposed in shared memory) and copied to contiguous for the backward,
whose row tiles are native's. The backward asks L2 for each program's next
tile while it works on the current one, and every kernel starts as a
programmatic dependent launch (waiting on the kernel before), so its launch
overlaps that kernel's end.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it. The packed f32x2
arithmetic needs sm_100 or newer, and the bits of ``ex2.approx`` and
``rcp.approx`` are the GPU's.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

from torchtitan_kernels.kernels.triton.exact_div import _asm, _expf_scalar
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    forward_lanes,
    reduce_rows_layout,
    rsqrt_approx_ftz,
    vector_width,
    weight_grad_programs,
)

V = 128  # the head dim every model normalizes (MODEL_DIMS)
_VEC = tl.constexpr(vector_width(4))  # fp32 elements per 16-byte vector
_LANES = tl.constexpr(forward_lanes(V))


@triton.jit
def _over_v(s):
    # div.rn(s, 128): 128 = 2**7, so this multiply rounds the same exact
    # quotient (subnormal, infinite and NaN included)
    return s * 0.0078125


@triton.jit
def _half_cols():
    # [16, 4]: lane c's vector in one half of a row, columns 4 c + e
    return tl.arange(0, _LANES)[:, None] * _VEC + tl.arange(0, _VEC)[None, :]


@triton.jit
def _pair_cols():
    # [16, 2]: lane c's bf16 pairs in one half of a row, int32 index 2 c + j
    # (columns 4 c + 2 j and 4 c + 2 j + 1)
    return tl.arange(0, _LANES)[:, None] * 2 + tl.arange(0, 2)[None, :]


# Packed (f32x2) constants. MAGIC and K are libdevice expf's 0x4B400001 and
# 0x4B40007F less 127, so that the low bits of j are the exponent scale's
# biased exponent less 127, added to e's bits by one integer multiply-add.
_CONSTS = {
    "NC1": "BBBB989D",  # -log2(e) / 252
    "HALF": "3F000000",
    "C252": "437C0000",
    "MAGIC": "4B3FFF82",
    "K": "4B400000",
    "NL2E": "BFB8AA3B",  # -log2(e), high part
    "NL2ELO": "B2A57060",  # -log2(e), low part
    "ONE": "3F800000",
}
_CONST_REGS = ".reg .b64 %s;" % ", ".join(_CONSTS)
_CONST_MOVS = ["mov.b64 %s, {0f%s, 0f%s};" % (n, v, v) for n, v in _CONSTS.items()]


def _d(G):
    # d = 1 + expf(-G) for the pair G, |G| < 87: libdevice's steps without
    # .sat, the scale 2**(n - 127) as n - 127 added to e's exponent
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
        "add.rn.f32x2 d, ee, ONE;",
    ]


def _rcp():
    # rn = rcp.approx(-d). The negated steps below give -div.rn(., d) with
    # every intermediate the exact negation of the unnegated one's, and
    # keep the sign of a zero gate.
    return [
        "mov.b64 {ra, rb}, d;",
        "neg.f32 ra, ra;",
        "neg.f32 rb, rb;",
        "rcp.approx.ftz.f32 ra, ra;",
        "rcp.approx.ftz.f32 rb, rb;",
        "mov.b64 rn, {ra, rb};",
    ]


def _neg_silu_fast(G, QN):
    # QN = -div.rn(G, 1 + expf(-G)) for |G| < 87 (needs d, rn): one
    # correction from rcp.approx
    return [
        "mul.rn.f32x2 q0, rn, %s;" % G,
        "fma.rn.f32x2 er, d, q0, %s;" % G,
        "fma.rn.f32x2 %s, rn, er, q0;" % QN,
    ]


def _neg_sigmoid_fast(SN):
    # SN = -div.rn(1, 1 + expf(-G)) for |G| < 87 (needs d, rn): one Newton
    # step from rcp.approx
    return ["fma.rn.f32x2 er, d, rn, ONE;", "fma.rn.f32x2 %s, rn, er, rn;" % SN]


def _gate_max(words):
    # m = the largest |gate| of the bf16 pairs in words, as bf16 bits (u16x2,
    # then the larger half); NaN is above every number
    s = []
    for n, w in enumerate(words):
        s += ["and.b32 a, %s, 0x7FFF7FFF;" % w]
        s += ["mov.b32 m, a;"] if n == 0 else ["max.u16x2 m, m, a;"]
    return s + ["shr.u32 mh, m, 16;", "and.b32 m, m, 0xFFFF;", "max.u32 m, m, mh;"]


def _operands(outs, ins, pack):
    # $ names of pack-element outputs, then inputs
    def o(name, p):
        return "$%d" % (pack * outs.index(name) + p)

    def i(name, p):
        return "$%d" % (pack * len(outs) + pack * ins.index(name) + p)

    return o, i


def _constraints(outs, ins, kinds, pack):
    return ",".join(
        ("=" if n in outs else "") + kinds[n.rstrip("0123456789")]
        for n in outs + ins
        for _ in range(pack)
    )


# The forward. A thread holds lane c of two rows. Its x arrives either as the
# bf16 pairs (contiguous x, "w" variant) or as fp32 columns (token-minor x,
# "f" variant, after the transpose).


def _row_sums_ptx(words):
    # Two rows' sums of squares, each its lane's fma chain over columns 4 c ..
    # 4 c + 3, then 64 + 4 c .. 64 + 4 c + 3 (one packed fma per column of
    # the two rows), and each row's largest |gate| (bf16 bits). Bits 15 and
    # 31 of the maxima are 0, so adding their bits 15 and 31 to the chains
    # adds 0; it makes the sums wait for the gates, which keeps ptxas from
    # sinking the gates' loads below the sums' shuffles.
    xs = ["x%d" % k for k in range(4)] if words else ["c%d" % e for e in range(8)]
    outs, ins = ["s", "m"], xs + ["g%d" % k for k in range(4)]
    o, i = _operands(outs, ins, 2)
    s = [
        ".reg .b64 l, h, s;",
        ".reg .b32 u, v, w, z, a, m, mh, m0, m1, t, sa, sb;",
        "mov.b64 s, 0;",
    ]
    if words:
        for k in range(4):
            a, b = i("x%d" % k, 0), i("x%d" % k, 1)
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
    else:
        for e in range(8):
            s += [
                "mov.b64 l, {%s, %s};" % (i("c%d" % e, 0), i("c%d" % e, 1)),
                "fma.rn.f32x2 s, l, l, s;",
            ]
    for row in range(2):
        s += _gate_max([i("g%d" % k, row) for k in range(4)])
        s += ["mov.b32 m%d, m;" % row]
    s += [
        "mov.b64 {sa, sb}, s;",
        "max.u32 t, m0, m1;",
        "and.b32 t, t, 0x80008000;",
        "add.u32 sa, sa, t;",
        "add.u32 sb, sb, t;",
        "mov.b32 %s, sa;" % o("s", 0),
        "mov.b32 %s, sb;" % o("s", 1),
        "mov.b32 %s, m0;" % o("m", 0),
        "mov.b32 %s, m1;" % o("m", 1),
    ]
    return _asm(s), _constraints(
        outs, ins, {"s": "f", "m": "r", "x": "r", "c": "f", "g": "r"}, 2
    )


_FWD_PAIRS = 4  # elements per call of the gate's PTX: 2 rows x 2 pairs


def _gate_ptx(words):
    # bf16(((x * rstd) * w) * silu(g)) for a thread's pairs. Outputs: the
    # bf16 pairs of half a, then half b; inputs per element: x (pair, or its
    # low and high columns as fp32) and gate pair of each half, rstd, w low
    # and high of each half (fp32), the row's largest |gate|.
    P = _FWD_PAIRS
    xs = ["xa", "xb"] if words else ["xla", "xha", "xlb", "xhb"]
    outs = ["oa", "ob"]
    ins = xs + ["ga", "gb", "r", "wla", "wha", "wlb", "whb", "m"]
    o, i = _operands(outs, ins, P)
    s = [
        ".reg .pred p;",
        ".reg .b64 gx, x2, r2, w2, y, t, j, nf, rr, ee, d, rn, q0, er, q, o;",
        _CONST_REGS,
        ".reg .f32 ga, xl, ea, eb, ra, rb, ol, oh, ta, jf, nff, rf, ef, scf, df;",
        ".reg .f32 yl, yh, ql, qh, gn;",
        ".reg .b32 u, v, ja, jb, ji, gi, m, mh;",
        "max.u16x2 m, %s, %s;" % (i("m", 0), i("m", 1)),
    ]
    s += ["max.u16x2 m, m, %s;" % i("m", k) for k in range(2, P)]
    # every |g| < 87 (bf16 0x42AE; inf and NaN are above it): the fast path
    s += [
        "shr.u32 mh, m, 16;",
        "and.b32 m, m, 0xFFFF;",
        "max.u32 m, m, mh;",
        "setp.lt.u32 p, m, 0x42AE;",
        "@!p bra SLOW_${:uid};",
    ]
    s += _CONST_MOVS

    def x_pair(h, k):
        if words:
            x = i("x" + h, k)
            return [
                "shl.b32 u, %s, 16;" % x,
                "and.b32 v, %s, 0xFFFF0000;" % x,
                "mov.b64 x2, {u, v};",
            ]
        return ["mov.b64 x2, {%s, %s};" % (i("xl" + h, k), i("xh" + h, k))]

    elems = [(h, k) for h in "ab" for k in range(P)]
    for h, k in elems:
        g, r = i("g" + h, k), i("r", k)
        s += x_pair(h, k) + [
            # y = -((x * rstd) * w), from r = -rstd
            "mov.b64 r2, {%s, %s};" % (r, r),
            "mov.b64 w2, {%s, %s};" % (i("wl" + h, k), i("wh" + h, k)),
            "mul.rn.f32x2 y, x2, r2;",
            "mul.rn.f32x2 y, y, w2;",
            "shl.b32 u, %s, 16;" % g,
            "and.b32 v, %s, 0xFFFF0000;" % g,
            "mov.b64 gx, {u, v};",
        ]
        s += _d("gx") + _rcp() + _neg_silu_fast("gx", "q")
        s += [
            # (-y) * (-silu(g))
            "mul.rn.f32x2 o, y, q;",
            "mov.b64 {ol, oh}, o;",
            "cvt.rn.bf16x2.f32 %s, oh, ol;" % o("o" + h, k),
        ]
    # else the whole call: libdevice's expf (with .sat) and div.rn, per element
    s += ["bra DONE_${:uid};", "SLOW_${:uid}:"]
    for h, k in elems:
        g, r = i("g" + h, k), i("r", k)
        for lo, w, q, y in (
            (True, i("wl" + h, k), "ql", "yl"),
            (False, i("wh" + h, k), "qh", "yh"),
        ):
            unpack = "shl.b32 gi, %s, 16;" if lo else "and.b32 gi, %s, 0xFFFF0000;"
            if words:
                s += [unpack % i("x" + h, k), "mov.b32 xl, gi;"]
            else:
                s += ["mov.f32 xl, %s;" % i(("xl" if lo else "xh") + h, k)]
            s += [
                "mul.rn.f32 %s, xl, %s;" % (y, r),
                "mul.rn.f32 %s, %s, %s;" % (y, y, w),
            ]
            s += [unpack % g, "mov.b32 ga, gi;"] + _expf_scalar("ga")
            s += [
                "add.rn.f32 df, ef, 0f3F800000;",
                "neg.f32 gn, ga;",
                "div.rn.f32 %s, gn, df;" % q,
                "mul.rn.f32 %s, %s, %s;" % (q, y, q),
            ]
        s += ["cvt.rn.bf16x2.f32 %s, qh, ql;" % o("o" + h, k)]
    s += ["DONE_${:uid}:"]
    kinds = ["=&r", "=&r"] + ["r" if words else "f"] * len(xs) + ["r", "r", "f"]
    kinds += ["f"] * 4 + ["r"]
    return _asm(s), ",".join(k for k in kinds for _ in range(P))


# Each direction's PTX and constraint strings are one constexpr tuple: Triton
# compares every global a kernel uses on each launch, about 0.7 us of host
# time apiece.
_FWD_ASM = tl.constexpr(
    _row_sums_ptx(True) + _gate_ptx(True) + _row_sums_ptx(False) + _gate_ptx(False)
)


@triton.jit
def _row_sums(args, TOKEN_MINOR: tl.constexpr):
    return tl.inline_asm_elementwise(
        _FWD_ASM[4 if TOKEN_MINOR else 0],
        _FWD_ASM[5 if TOKEN_MINOR else 1],
        args,
        dtype=(tl.float32, tl.int32),
        is_pure=True,
        pack=2,
    )


@triton.jit
def _gate(args, TOKEN_MINOR: tl.constexpr):
    # _FWD_PAIRS (4) pairs of each half per call
    return tl.inline_asm_elementwise(
        _FWD_ASM[6 if TOKEN_MINOR else 2],
        _FWD_ASM[7 if TOKEN_MINOR else 3],
        args,
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _weights(W, sh: tl.constexpr):
    # w at each pair's low and high columns of half a and half b, fp32,
    # broadcast to the pairs' layout sh = [rows, 16, 2] (loaded in that
    # layout: one 16-byte load per lane and a split cost the forward a layout
    # conversion)
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    wc = _pair_cols()[None, :, :]
    if W.dtype.element_ty == tl.bfloat16:
        W2 = W.to(tl.pointer_type(tl.int32))
        wpa = tl.load(W2 + wc)
        wpb = tl.load(W2 + wc + P // 2)
        wla = (wpa << 16).to(tl.float32, bitcast=True)
        wha = (wpa & -65536).to(tl.float32, bitcast=True)
        wlb = (wpb << 16).to(tl.float32, bitcast=True)
        whb = (wpb & -65536).to(tl.float32, bitcast=True)
    else:
        wla = tl.load(W + 2 * wc)
        wha = tl.load(W + 2 * wc + 1)
        wlb = tl.load(W + 2 * wc + N // 2)
        whb = tl.load(W + 2 * wc + N // 2 + 1)
    return (
        tl.broadcast_to(wla, sh),
        tl.broadcast_to(wha, sh),
        tl.broadcast_to(wlb, sh),
        tl.broadcast_to(whb, sh),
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
    T,
    H,
    BM: tl.constexpr,
    TOKEN_MINOR: tl.constexpr,
    EVEN: tl.constexpr,
):
    # BM rows per program, 2 per thread; rows as 64 int32 (bf16 pairs).
    # Every global load is issued before the first use of any of them.
    # Launched dependent on the kernel before (programmatic dependent
    # launch): waits for it first.
    gdc_wait()
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    pc = _pair_cols()
    L: tl.constexpr = pc.shape[0]
    sh: tl.constexpr = [BM, L, 2]
    G2 = G.to(tl.pointer_type(tl.int32))
    O2 = OUT.to(tl.pointer_type(tl.int32))
    if TOKEN_MINOR:
        # x's storage is [H, V, T]: a program takes BM tokens of one head, and
        # its x loads run along the tokens (lane c's columns 4 c + e, split
        # into the pairs after the load).
        t = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        h = tl.program_id(1).to(tl.int64)
        rows = t * H + h
        rmask = t < T
        m3 = rmask[:, None, None]
        xoffs = h * N * T + _half_cols()[None, :, :] * T + t[:, None, None]
        if EVEN:
            x0 = tl.load(X + xoffs)
            x1 = tl.load(X + xoffs + (N // 2) * T)
        else:
            x0 = tl.load(X + xoffs, mask=m3, other=0.0)
            x1 = tl.load(X + xoffs + (N // 2) * T, mask=m3, other=0.0)
    else:
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        rmask = rows < M
        m3 = rmask[:, None, None]
    offs = rows[:, None, None] * P + pc[None, :, :]
    if not TOKEN_MINOR:
        X2 = X.to(tl.pointer_type(tl.int32))
        if EVEN:
            xa = tl.load(X2 + offs)
            xb = tl.load(X2 + offs + P // 2)
        else:
            xa = tl.load(X2 + offs, mask=m3, other=0)
            xb = tl.load(X2 + offs + P // 2, mask=m3, other=0)
    if EVEN:
        ga = tl.load(G2 + offs)
        gb = tl.load(G2 + offs + P // 2)
    else:
        ga = tl.load(G2 + offs, mask=m3, other=0)
        gb = tl.load(G2 + offs + P // 2, mask=m3, other=0)
    wla, wha, wlb, whb = _weights(W, sh)
    ga0, ga1 = tl.split(ga)
    gb0, gb1 = tl.split(gb)
    if TOKEN_MINOR:
        xla, xha = tl.split(tl.reshape(x0.to(tl.float32), [BM, L, 2, 2]))
        xlb, xhb = tl.split(tl.reshape(x1.to(tl.float32), [BM, L, 2, 2]))
        c0, c2 = tl.split(xla)
        c1, c3 = tl.split(xha)
        c4, c6 = tl.split(xlb)
        c5, c7 = tl.split(xhb)
        s, gmax = _row_sums(
            [c0, c1, c2, c3, c4, c5, c6, c7, ga0, ga1, gb0, gb1], TOKEN_MINOR
        )
    else:
        xa0, xa1 = tl.split(xa)
        xb0, xb1 = tl.split(xb)
        s, gmax = _row_sums([xa0, xa1, xb0, xb1, ga0, ga1, gb0, gb1], TOKEN_MINOR)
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
    r3 = tl.broadcast_to(-rstd[:, :, None], sh)
    m3g = tl.broadcast_to(gmax[:, :, None], sh)
    if TOKEN_MINOR:
        oa, ob = _gate(
            [xla, xha, xlb, xhb, ga, gb, r3, wla, wha, wlb, whb, m3g], TOKEN_MINOR
        )
    else:
        oa, ob = _gate([xa, xb, ga, gb, r3, wla, wha, wlb, whb, m3g], TOKEN_MINOR)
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


def _neg_silu_sigmoid_full(G, QN, SN):
    # -SiLU and -sigmoid with libdevice's expf (with .sat) and div.rn, per
    # element
    s = ["mov.b64 {ga, gb}, %s;" % G]
    for g, q, sg in (("ga", "qa", "sa"), ("gb", "qb", "sb")):
        s += _expf_scalar(g)
        s += [
            "add.rn.f32 df, ef, 0f3F800000;",
            "neg.f32 gn, %s;" % g,
            "div.rn.f32 %s, gn, df;" % q,
            "div.rn.f32 %s, 0fBF800000, df;" % sg,
        ]
    return s + ["mov.b64 %s, {qa, qb};" % QN, "mov.b64 %s, {sa, sb};" % SN]


_BWD_GATE_OUTS = (
    ["s"]
    + ["gg%d" % k for k in range(4)]
    + ["wd%d" % e for e in range(8)]
    + ["acc%d" % e for e in range(8)]
)
_BWD_GATE_INS = (
    ["x%d" % k for k in range(4)]
    + ["g%d" % k for k in range(4)]
    + ["dy%d" % k for k in range(4)]
    + ["r"]
    + ["w%d" % e for e in range(8)]
    + ["ai%d" % e for e in range(8)]
)


def _neg_pair(src, dst):
    # dst = -src (ptxas folds it into the consumer's operand)
    return [
        "mov.b64 {na, nb}, %s;" % src,
        "neg.f32 na, na;",
        "neg.f32 nb, nb;",
        "mov.b64 %s, {na, nb};" % dst,
    ]


def _bwd_gate_ptx():
    # Outputs: the row dot's lane chain, s = fma(xh, wdy, s) over the 8
    # columns; grad_gate's bf16 pairs, bf16(((dy * (xh * w)) * S) * fma(G, 1
    # - S, 1)); wdy = dn * w and the weight gradient's row slots, acc =
    # fma(dn, xh, acc), per column, with dn = dy * Q. Q and S are the SiLU
    # and the sigmoid of the gate, xh = x * rstd. From QN = -Q and SN = -S:
    # dn = dy * -QN, ds * S = ds * -SN, 1 - S = SN + 1, each exactly native's
    # (signed zeros included). The fast path runs first; if some gate of the
    # call is |g| >= 87 or NaN, the call reruns with libdevice's expf and
    # div.rn.
    o, i = _operands(_BWD_GATE_OUTS, _BWD_GATE_INS, 2)
    s = [
        ".reg .pred p;",
        ".reg .b64 X, G, D, R, W, xh, S, Q, NQ, NS, dn, xw, ds, om, A, gg, wdy, ch;",
        ".reg .b64 GL, AC, t, j, nf, rr, ee, d, rn, q0, er;",
        _CONST_REGS,
        ".reg .f32 ga, gb, ea, eb, ra, rb, qa, qb, sa, sb, ta, jf, nff, rf, ef;",
        ".reg .f32 scf, df, gn, na, nb, l0, l1, h0, h1, m;",
        ".reg .b32 u, v, ja, jb, ji;",
    ]
    s += _CONST_MOVS
    s += ["mov.b64 R, {%s, %s};" % (i("r", 0), i("r", 1))]

    def path(full):
        b = ["mov.b64 ch, 0;"]
        for k in range(4):
            for lo in (True, False):
                e = 2 * k + (0 if lo else 1)
                b += _unpack_rows("X", i("x%d" % k, 0), i("x%d" % k, 1), lo)
                b += _unpack_rows("G", i("g%d" % k, 0), i("g%d" % k, 1), lo)
                if not full:
                    # the largest |g| (NaN above every number)
                    b += ["mov.b64 {ga, gb}, G;", "abs.f32 ga, ga;", "abs.f32 gb, gb;"]
                    b += (
                        ["max.NaN.f32 m, ga, gb;"]
                        if e == 0
                        else [
                            "max.NaN.f32 m, m, ga;",
                            "max.NaN.f32 m, m, gb;",
                        ]
                    )
                b += _unpack_rows("D", i("dy%d" % k, 0), i("dy%d" % k, 1), lo)
                b += ["mov.b64 W, {%s, %s};" % (i("w%d" % e, 0), i("w%d" % e, 1))]
                b += ["mov.b64 AC, {%s, %s};" % (i("ai%d" % e, 0), i("ai%d" % e, 1))]
                b += ["mul.rn.f32x2 xh, X, R;"]
                if full:
                    b += _neg_silu_sigmoid_full("G", "Q", "S")
                else:
                    b += _d("G") + _rcp() + _neg_sigmoid_fast("S")
                    b += _neg_silu_fast("G", "Q")
                b += _neg_pair("Q", "NQ") + _neg_pair("S", "NS")
                b += [
                    "mul.rn.f32x2 dn, D, NQ;",
                    "mul.rn.f32x2 xw, xh, W;",
                    "mul.rn.f32x2 ds, D, xw;",
                    "add.rn.f32x2 om, S, ONE;",
                    "fma.rn.f32x2 A, G, om, ONE;",
                    "mul.rn.f32x2 gg, ds, NS;",
                    "mul.rn.f32x2 gg, gg, A;",
                    "mul.rn.f32x2 wdy, dn, W;",
                    "fma.rn.f32x2 ch, xh, wdy, ch;",
                    "fma.rn.f32x2 AC, dn, xh, AC;",
                    "mov.b64 {%s, %s}, wdy;" % (o("wd%d" % e, 0), o("wd%d" % e, 1)),
                    "mov.b64 {%s, %s}, AC;" % (o("acc%d" % e, 0), o("acc%d" % e, 1)),
                ]
                if lo:
                    b += ["mov.b64 GL, gg;"]
                else:
                    b += ["mov.b64 {l0, l1}, GL;", "mov.b64 {h0, h1}, gg;"]
                    b += ["cvt.rn.bf16x2.f32 %s, h0, l0;" % o("gg%d" % k, 0)]
                    b += ["cvt.rn.bf16x2.f32 %s, h1, l1;" % o("gg%d" % k, 1)]
        return b + ["mov.b64 {%s, %s}, ch;" % (o("s", 0), o("s", 1))]

    # every |g| < 87 (inf and NaN are above it): the fast path's results
    # stand
    s += path(False) + ["setp.lt.f32 p, m, 0f42AE0000;", "@p bra DONE_${:uid};"]
    s += path(True) + ["DONE_${:uid}:"]
    return _asm(s)


_BWD_INPUT_OUTS = ["dx%d" % k for k in range(4)]
_BWD_INPUT_INS = (
    ["x%d" % k for k in range(4)] + ["wd%d" % e for e in range(8)] + ["r", "mean"]
)


def _bwd_input_ptx():
    # Outputs: grad_x's bf16 pairs, bf16(fma(-xh, mean, wdy) * rstd).
    o, i = _operands(_BWD_INPUT_OUTS, _BWD_INPUT_INS, 2)
    s = [
        ".reg .b64 X, R, NM, WD, xh, dx, DL;",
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
                "mov.b64 WD, {%s, %s};" % (i("wd%d" % e, 0), i("wd%d" % e, 1)),
                "mul.rn.f32x2 xh, X, R;",
                # fma(-xh, mean, wdy) == fma(xh, -mean, wdy)
                "fma.rn.f32x2 dx, xh, NM, WD;",
                "mul.rn.f32x2 dx, dx, R;",
            ]
            if lo:
                s += ["mov.b64 DL, dx;"]
            else:
                s += ["mov.b64 {l0, l1}, DL;", "mov.b64 {h0, h1}, dx;"]
                s += ["cvt.rn.bf16x2.f32 %s, h0, l0;" % o("dx%d" % k, 0)]
                s += ["cvt.rn.bf16x2.f32 %s, h1, l1;" % o("dx%d" % k, 1)]
    return _asm(s)


def _pairs(constraints):
    # one constraint per element of each pack=2 operand. Outputs written
    # before the last input is read are early-clobber ("=&"): LLVM may
    # otherwise give an output an input's register.
    return ",".join(c for c in constraints for _ in range(2))


_BWD_ASM = tl.constexpr(
    (
        _bwd_gate_ptx(),
        _pairs(["=&f"] + ["=&r"] * 4 + ["=&f"] * 16 + ["r"] * 12 + ["f"] * 17),
        _bwd_input_ptx(),
        _pairs(["=&r"] * 4 + ["r"] * 4 + ["f"] * 10),
    )
)


@triton.jit
def _bwd_gate(args):
    return tl.inline_asm_elementwise(
        _BWD_ASM[0],
        _BWD_ASM[1],
        args,
        dtype=(tl.float32,) + (tl.int32,) * 4 + (tl.float32,) * 16,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _bwd_input(args):
    return tl.inline_asm_elementwise(
        _BWD_ASM[2],
        _BWD_ASM[3],
        args,
        dtype=(tl.int32,) * 4,
        is_pure=True,
        pack=2,
    )


# One thread of the program asks L2 for nbytes at ptr (16-byte aligned, a
# multiple of 16 bytes), without waiting; no registers hold the data.
_PREFETCH_L2 = tl.constexpr(
    "{ .reg .pred p; .reg .b32 t; mov.u32 t, %tid.x; setp.eq.u32 p, t, 0; "
    "@p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }"
)


@triton.jit
def _prefetch_l2(ptr, nbytes):
    return tl.inline_asm_elementwise(
        _PREFETCH_L2, "=r,l,r", [ptr, nbytes], dtype=tl.int32, is_pure=False, pack=1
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
    PREFETCH: tl.constexpr,
):
    # Program b is native's backward block b (see the module docstring); a
    # row's slot is its index in its tile. Every asm operand is in the bf16
    # pairs' layout split by pair ([8 rows, 16 lanes]), which keeps tl.sum's
    # halving tree over the lanes. Launched dependent on the kernel before
    # (programmatic dependent launch): waits for it first.
    gdc_wait()
    BM: tl.constexpr = 8
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    pid = tl.program_id(0)
    pc = _pair_cols()
    L: tl.constexpr = pc.shape[0]
    sh: tl.constexpr = [BM, L, 2]
    wla, wha, wlb, whb = _weights(W, sh)
    w0, w2 = tl.split(wla)
    w1, w3 = tl.split(wha)
    w4, w6 = tl.split(wlb)
    w5, w7 = tl.split(whb)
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
    lane = tl.arange(0, L)[None, :]
    for t in range(pid, tl.cdiv(M, BM), NPROG):
        # L2 prefetch of the program's next tile (whole tiles only)
        if PREFETCH:
            if (t + NPROG + 1) * BM <= M:
                nxt = (t + NPROG).to(tl.int64) * (BM * N)
                _prefetch_l2(X + nxt, BM * N * 2)
                _prefetch_l2(G + nxt, BM * N * 2)
                _prefetch_l2(DY + nxt, BM * N * 2)
        rows = t.to(tl.int64) * BM + tl.arange(0, BM)
        m3 = (rows < M)[:, None, None]
        offs = rows[:, None, None] * P + pc[None, :, :]
        # each thread loads its rows' rstd in the pairs' layout (tl.load
        # would load them in another and move them through shared memory)
        r = tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; "
            "@p ld.global.nc.b32 $0, [$1]; }",
            "=r,l,r",
            [
                RSTD + rows[:, None] + lane * 0,
                ((rows < M)[:, None] & (lane >= 0)).to(tl.int32),
            ],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        if EVEN:
            xa = tl.load(X2 + offs)
            xb = tl.load(X2 + offs + P // 2)
            ga = tl.load(G2 + offs)
            gb = tl.load(G2 + offs + P // 2)
            da = tl.load(D2 + offs)
            db = tl.load(D2 + offs + P // 2)
        else:
            # Rows past M add fma(0, 0, acc) == acc to the row slots (acc
            # starts at +0 and stays off -0).
            xa = tl.load(X2 + offs, mask=m3, other=0)
            xb = tl.load(X2 + offs + P // 2, mask=m3, other=0)
            ga = tl.load(G2 + offs, mask=m3, other=0)
            gb = tl.load(G2 + offs + P // 2, mask=m3, other=0)
            da = tl.load(D2 + offs, mask=m3, other=0)
            db = tl.load(D2 + offs + P // 2, mask=m3, other=0)
        x0, x1 = tl.split(xa)
        x2, x3 = tl.split(xb)
        g0, g1 = tl.split(ga)
        g2, g3 = tl.split(gb)
        d0, d1 = tl.split(da)
        d2, d3 = tl.split(db)
        out = _bwd_gate(
            [x0, x1, x2, x3, g0, g1, g2, g3, d0, d1, d2, d3, r]
            + [w0, w1, w2, w3, w4, w5, w6, w7, a0, a1, a2, a3, a4, a5, a6, a7]
        )
        s, gg0, gg1, gg2, gg3, n0, n1, n2, n3, n4, n5, n6, n7 = out[:13]
        a0, a1, a2, a3, a4, a5, a6, a7 = out[13:]
        if EVEN:
            tl.store(DG2 + offs, tl.join(gg0, gg1))
            tl.store(DG2 + offs + P // 2, tl.join(gg2, gg3))
        else:
            tl.store(DG2 + offs, tl.join(gg0, gg1), mask=m3)
            tl.store(DG2 + offs + P // 2, tl.join(gg2, gg3), mask=m3)
        # the lanes' halving tree (tl.sum's butterfly), then div.rn(., 128)
        mean = _over_v(tl.sum(s, axis=1, keep_dims=True))
        dx0, dx1, dx2, dx3 = _bwd_input(
            [x0, x1, x2, x3, n0, n1, n2, n3, n4, n5, n6, n7, r]
            + [tl.broadcast_to(mean, [BM, L])]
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


@triton.jit
def _reduce_rows_kernel(
    PART, DW, NB, N, COLS: tl.constexpr, THREADS: tl.constexpr, U: tl.constexpr
):
    # rmsnorm_order's reduce_rows_kernel, the same adds in the same order,
    # with its row loop's loads issued U at a time (it issues 4, each batch a
    # round trip to L2); launched dependent on the backward (programmatic
    # dependent launch), it waits for it first. Rows past NB add +0, as
    # there: acc starts at +0 and never becomes -0, so extra +0 changes
    # nothing.
    gdc_wait()
    G: tl.constexpr = THREADS // COLS
    NWARP: tl.constexpr = THREADS // 32
    GPW: tl.constexpr = 32 // COLS
    c = tl.program_id(0) * COLS + tl.arange(0, COLS)
    cmask = c < N
    r0 = tl.arange(0, G)
    acc = tl.zeros([G, COLS], tl.float32)
    for k0 in range(0, tl.cdiv(NB, G), U):
        for u in tl.static_range(U):
            rows = r0 + (k0 + u) * G
            m = (rows < NB)[:, None] & cmask[None, :]
            acc += tl.load(
                PART + rows.to(tl.int64)[:, None] * N + c[None, :], mask=m, other=0.0
            )
    s = tl.reshape(acc, [NWARP, GPW, COLS])
    if GPW >= 2:
        s = tl.sum(tl.reshape(s, [NWARP, GPW // 2, 2, COLS]), axis=2)
    if GPW >= 4:
        s = tl.sum(tl.reshape(s, [NWARP, GPW // 4, 2, COLS]), axis=2)
    if GPW >= 8:
        s = tl.sum(tl.reshape(s, [NWARP, GPW // 8, 2, COLS]), axis=2)
    s = tl.reshape(s, [NWARP, COLS])
    widx = tl.arange(0, NWARP)[:, None]
    out = tl.sum(tl.where(widx == 0, s, 0.0), axis=0)
    for i in tl.static_range(1, NWARP):
        out = out + tl.sum(tl.where(widx == i, s, 0.0), axis=0)
    tl.store(DW + c, out, mask=cmask)


# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own; no flushed subnormals.
_LAUNCH = {"enable_fp_fusion": False, "enable_reflect_ftz": False}


def covers(x_THV, gate_THV, weight_V) -> bool:
    """Whether these kernels take the inputs: bf16 x and gate of one shape
    [T, H, 128] with at least one row, x contiguous or token-minor (storage
    [H, V, T]), and a bf16 or fp32 weight [128]. Native's bits for other x
    layouts aren't checked."""
    return (
        x_THV.dtype == torch.bfloat16
        and gate_THV.dtype == torch.bfloat16
        and weight_V.dtype in (torch.bfloat16, torch.float32)
        and x_THV.dim() == 3
        and x_THV.shape == gate_THV.shape
        and x_THV.shape[-1] == V
        and tuple(weight_V.shape) == (V,)
        and x_THV.numel() > 0
        and (x_THV.is_contiguous() or x_THV.permute(1, 2, 0).is_contiguous())
    )


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t``, or a copy of it if it isn't 4-byte aligned: the kernels load
    rows (and a bf16 weight) as int32 pairs of bf16 (a misaligned tensor
    faulted them)."""
    return t.clone() if t.data_ptr() % 4 else t


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    T, H, _ = x_THV.shape
    token_minor = not x_THV.is_contiguous()
    if not token_minor:  # a token-minor x loads as bf16
        x_THV = _aligned(x_THV)
    gate_MV = _aligned(gate_THV.contiguous()).view(-1, V)
    weight_V = _aligned(weight_V.contiguous())
    num_rows = gate_MV.shape[0]
    out_MV = torch.empty_like(gate_MV)
    rstd_M = torch.empty(num_rows, device=gate_MV.device, dtype=torch.float32)
    # Rows don't interact in the forward: any block of rows, 2 per thread.
    block_rows = 16 if token_minor else 8
    grid = (
        (triton.cdiv(T, block_rows), H)
        if token_minor
        else (triton.cdiv(num_rows, block_rows),)
    )
    _forward_kernel[grid](
        x_THV,
        gate_MV,
        weight_V,
        out_MV,
        rstd_M,
        eps,
        num_rows,
        T,
        H,
        BM=block_rows,
        TOKEN_MINOR=token_minor,
        EVEN=(T if token_minor else num_rows) % block_rows == 0,
        num_warps=block_rows // 4,
        launch_pdl=True,
        **_LAUNCH,
    )
    return out_MV.view(x_THV.shape), rstd_M


def backward(grad_THV, x_THV, gate_THV, weight_V, rstd_M):
    """``x``'s, the gate's and the weight's gradients."""
    x_MV = _aligned(x_THV.contiguous()).view(-1, V)
    gate_MV = _aligned(gate_THV.contiguous()).view(-1, V)
    grad_MV = _aligned(grad_THV.contiguous()).view(-1, V)
    weight_V = _aligned(weight_V.contiguous())
    num_rows = x_MV.shape[0]
    grad_x_MV = torch.empty_like(x_MV)
    grad_gate_MV = torch.empty_like(x_MV)
    sm_count = torch.cuda.get_device_properties(x_MV.device).multi_processor_count
    blocks = weight_grad_programs(num_rows, V, sm_count)
    partial = torch.empty(blocks, V, device=x_MV.device, dtype=torch.float32)
    # 2 warps per program (2 rows per thread): at 128 registers, 8 programs
    # per SM. One warp of 4 rows per thread needs more than 128 registers
    # (the SiLU's and the sigmoid's steps), and spills.
    _backward_kernel[(blocks,)](
        x_MV,
        gate_MV,
        weight_V,
        grad_MV,
        rstd_M,
        grad_x_MV,
        grad_gate_MV,
        partial,
        num_rows,
        blocks,
        EVEN=num_rows % 8 == 0,
        # the L2 prefetch takes 16-byte aligned rows (2 KB tiles)
        PREFETCH=all(t.data_ptr() % 16 == 0 for t in (x_MV, gate_MV, grad_MV)),
        num_warps=2,
        launch_pdl=True,
        **_LAUNCH,
    )
    grad_weight_V = torch.empty(V, device=x_MV.device, dtype=torch.float32)
    cols, threads = reduce_rows_layout(blocks, V)
    _reduce_rows_kernel[(V // cols,)](
        partial,
        grad_weight_V,
        blocks,
        V,
        COLS=cols,
        THREADS=threads,
        U=8,
        num_warps=threads // 32,
        launch_pdl=True,
        **_LAUNCH,
    )
    return (
        grad_x_MV.view(x_THV.shape),
        grad_gate_MV.view(x_THV.shape),
        grad_weight_V.to(weight_V.dtype),
    )
