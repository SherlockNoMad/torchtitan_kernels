# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``input_dtype_sigmoid_gated_rmsnorm`` that match its
native reference bit for bit on the validated environment below.

Native (eager) casts ``x`` to fp32, runs torch's native CuTe-DSL RMSNorm
(torch._native) on the fp32 rows without a weight, rounds the result to bf16,
multiplies by the bf16 weight (rounding again), multiplies by ATen's fp32
sigmoid of the gate and casts back to bf16. In backward it runs ATen's
elementwise gradients of the casts, the products and the sigmoid, the weight
gradient as ATen's sum over rows of a bf16 product, and that RMSNorm's input
gradient. These kernels do the whole forward in one pass and the backward in
one pass plus the weight gradient's final sum, with every rounding native
makes:

- RMSNorm rows of V = 128 fp32, in the fused kernel's order
  (``kernels/triton/rmsnorm_order.py``): 16-byte vectors (4 fp32), 16 lanes
  per row; lane ``c`` holds vectors ``c`` and ``c + 16`` (columns ``4 c + e``
  and ``64 + 4 c + e``), adds an fp32 fma chain over them, and the lanes
  combine by halving tree. ``rstd = rsqrt.approx.ftz(div.rn(s, V) + eps)``;
  ``y = x * rstd``.
- ``nb = bf16(y)``, ``nbw = bf16(nb * w)``; ATen's sigmoid
  ``s = 1 / (1 + exp(-g))`` with CUDA's ``expf`` and IEEE division;
  ``out = bf16(nbw * s)``.
- Backward: ``grad_gate = bf16((dy * nbw * (1 - s)) * s)`` (ATen's sigmoid
  backward of the product's gradient); ``d_nbw = bf16(dy * s)``;
  ``dn = bf16(d_nbw * w)``; the norm's input gradient over the same lanes,
  ``s = fma(x * rstd, dn, s)``, ``mean = div.rn(s, V)``,
  ``grad_x = bf16(fma(-(x * rstd), mean, dn) * rstd)`` (the norm folds that
  multiply into the subtraction when it has no weight).
- The weight gradient sums the bf16 product ``bf16(d_nbw * nb)`` over the
  M = T * H rows in the order of ATen's CUDA sum (Reduce.cuh, as
  ``kernels/triton/column_sum_order.py`` spells it out), which native's
  autograd runs on that product, without writing it. ATen's sum of a
  contiguous [M, 128] over M gives each thread 4 adjacent columns:
  - With M >= 64 its block's 4 warps split the rows (Y = 4), else one thread
    adds them all (Y = 1). With Y = 4 and ceil(M / 4) >= 256 values per
    thread, C = clamp(SMs * maxThreadsPerSM / 128, ceil(M / 1024),
    ceil(M / 64)) blocks split them too; else C = 1.
  - Warp y of block c adds rows (c + k C) Y + y, k = 0, 1, ..., the k-th into
    accumulator k % 4 (each from +0), then ((a0 + a1) + a2) + a3.
  - A block's warps fold by halving offsets, (t0 + t2) + (t1 + t3). With
    C > 1, warp y' then adds blocks y', y' + 4, ... from +0, in order, and
    those fold the same way.
  - Past 2^23 rows (32-bit indexing) the rows halve recursively, first half
    floor(M / 2); each part sums as above, and the parts add in fp32 in row
    order.
  ``grad_weight`` is the result cast to bf16.

How the kernels compute it (none of it changes the bits):

- Rows load as int32 pairs of bf16 (lane ``c`` holds pairs ``2 c + j`` of
  each half, columns ``4 c + 2 j`` and ``+ 1``), and every inline-asm operand
  stays in that layout split by pair, so ``tl.sum`` over the lanes is the
  halving tree. Every multi-step asm block's outputs are early-clobber.
- Forward: ``sigmoid_gated_rmsnorm``'s kernel (its row sums' and sigmoid's
  PTX: the same fma chain, and for bf16 gates with ``|g| < 87`` libdevice's
  ``expf`` steps and one Newton step from ``rcp.approx``, checked against
  ``div.rn`` on every such gate; else ``expf`` and ``div.rn``), with this
  op's rounding: ``nb`` by ``cvt.rn.bf16x2`` of ``x * rstd``, ``nbw`` by
  ``mul.rn.bf16x2`` with the weight's pairs (bf16 x bf16 is exact in fp32,
  so that rounds once, as ATen's bf16 multiply does).
- Backward: a program per block of ATen's sum, 16 rows an iteration
  (``k = 4 i .. 4 i + 3`` of its 4 warps' rows). Two rows per asm call, in
  packed f32x2 arithmetic; ``nbw``, ``dn`` and the weight gradient's term by
  ``mul.rn.bf16x2``; ``dy * nbw`` (both bf16, an exact product) as a
  mixed-precision fma with -0, and each term added into its fp32 row slot by
  a mixed-precision add, without unpacking them; an L2 prefetch of the
  program's next 16 rows.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    row_pieces,
)
from torchtitan_kernels.kernels.triton.exact_div import (
    _asm,
    _expf_scalar,
    sigmoid_rn,
)
from torchtitan_kernels.kernels.triton.sigmoid_gated_rmsnorm.kernels import (
    _FWD_CONSTS,
    _FWD_PAIRS,
    _operands,
    _pairs,
    _row_sums_ptx,
    _sigmoid_fast,
    _sigmoid_full,
    _sigmoid_ptx,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    forward_lanes,
    rsqrt_approx_ftz,
    split4,
    vector_width,
)

V = 128  # the head dim every model normalizes (MODEL_DIMS)
_VEC = tl.constexpr(vector_width(4))  # fp32 elements per 16-byte vector
_LANES = tl.constexpr(forward_lanes(V))
# The backward's lanes are the forward's at this width: one row layout.
assert backward_lanes(V, 4) == forward_lanes(V)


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
def _chain(a, b, s, BM: tl.constexpr):
    # s = fma(a_e, b_e, s) over a lane's 4 elements of one half, in order
    a0, a1, a2, a3 = split4(a, BM, _LANES)
    b0, b1, b2, b3 = split4(b, BM, _LANES)
    s = tl.fma(a0, b0, s)
    s = tl.fma(a1, b1, s)
    s = tl.fma(a2, b2, s)
    return tl.fma(a3, b3, s)


@triton.jit
def _row_dot2(a0, a1, b0, b1, BM: tl.constexpr):
    # The row's sum of a * b in the fused RMSNorm's order, from its halves
    # ([BM, 16, 4] each, lane c holding columns 4 c + e and 64 + 4 c + e): each
    # lane's chain over its two vectors, then the 16 lanes' halving tree, which
    # is tl.sum's butterfly over one value per lane.
    s = _chain(a0, b0, tl.zeros([BM, _LANES], tl.float32), BM)
    s = _chain(a1, b1, s, BM)
    return tl.sum(s, axis=1)


@triton.jit
def _pair_cols():
    # [16, 2]: lane c's bf16 pairs in one half of a row, int32 index 2 c + j
    # (columns 4 c + 2 j and 4 c + 2 j + 1)
    return tl.arange(0, _LANES)[:, None] * 2 + tl.arange(0, 2)[None, :]


def _nbw_steps(x, r, w):
    # nbw = bf16(bf16(x * rstd) * w) for one int32 x pair into the b64 n2
    # (fp32 pair): the norm's fp32 product rounded to bf16, then the bf16
    # weight's product rounded once (bf16 x bf16 is exact in fp32)
    return [
        "shl.b32 u, %s, 16;" % x,
        "and.b32 v, %s, 0xFFFF0000;" % x,
        "mov.b64 x2, {u, v};",
        "mov.b64 r2, {%s, %s};" % (r, r),
        "mul.rn.f32x2 y, x2, r2;",
        "mov.b64 {yl, yh}, y;",
        "cvt.rn.bf16x2.f32 nb, yh, yl;",
        "mul.rn.bf16x2 nbw, nb, %s;" % w,
        "shl.b32 u, nbw, 16;",
        "and.b32 v, nbw, 0xFFFF0000;",
        "mov.b64 n2, {u, v};",
    ]


_NBW_REGS = [
    ".reg .b64 x2, r2, y, n2;",
    ".reg .b32 u, v, nb, nbw;",
    ".reg .f32 yl, yh;",
]


def _combine_ptx():
    # bf16(nbw * q) for a thread's pairs, q the gate's sigmoid (fp32). Outputs
    # $0..$3 (half a), $4..$7 (half b): bf16 pairs; inputs per element: x
    # pair a, x pair b, rstd, the weight's bf16 pairs a and b, then q low a,
    # high a, low b, high b.
    P = _FWD_PAIRS
    names = ["xa", "xb", "r", "wa", "wb", "qla", "qha", "qlb", "qhb"]

    def op(name, k):
        return "$%d" % (2 * P + names.index(name) * P + k)

    s = _NBW_REGS + [".reg .b64 q2, o;", ".reg .f32 ol, oh;"]
    for h in "ab":
        for k in range(P):
            s += _nbw_steps(op("x" + h, k), op("r", k), op("w" + h, k))
            s += [
                "mov.b64 q2, {%s, %s};" % (op("ql" + h, k), op("qh" + h, k)),
                "mul.rn.f32x2 o, n2, q2;",
                "mov.b64 {ol, oh}, o;",
                "cvt.rn.bf16x2.f32 $%d, oh, ol;" % ((0 if h == "a" else P) + k),
            ]
    return _asm(s)


def _gate_ptx():
    # _sigmoid's and _combine's steps in one block after the row sums: the
    # fast path for every element when the call's gates are all |g| < 87,
    # else libdevice's expf and div.rn per element. Outputs $0..$7 as
    # _combine's; inputs per element: x pair a, gate pair a, x pair b, gate
    # pair b, rstd, the weight's bf16 pairs a and b, then the row's packed
    # |gate| maximum.
    P = _FWD_PAIRS
    names = ["xa", "ga", "xb", "gb", "r", "wa", "wb", "m"]

    def op(name, k):
        return "$%d" % (2 * P + names.index(name) * P + k)

    s = _NBW_REGS + [
        ".reg .pred p;",
        ".reg .b64 gx, t, j, nf, rr, ee, nd, rc, er, q, o;",
        ".reg .b64 %s;" % ", ".join(_FWD_CONSTS),
        ".reg .f32 ga, ea, eb, ra, rb, ol, oh, ta, jf, nff, rf, ef, scf, df;",
        ".reg .f32 nl, nh, ql, qh;",
        ".reg .b32 ja, jb, ji, gi, m, mh;",
        "max.u16x2 m, %s, %s;" % (op("m", 0), op("m", 1)),
    ]
    for k in range(2, P):
        s += ["max.u16x2 m, m, %s;" % op("m", k)]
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
        g = op("g" + h, k)
        out = "$%d" % ((0 if h == "a" else P) + k)
        s += _nbw_steps(op("x" + h, k), op("r", k), op("w" + h, k))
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
            "mul.rn.f32x2 o, n2, q;",
            "mov.b64 {ol, oh}, o;",
            "cvt.rn.bf16x2.f32 %s, oh, ol;" % out,
        ]
    s += ["bra DONE_${:uid};", "SLOW_${:uid}:"]
    for h, k in elems:
        g = op("g" + h, k)
        out = "$%d" % ((0 if h == "a" else P) + k)
        s += _nbw_steps(op("x" + h, k), op("r", k), op("w" + h, k))
        s += ["mov.b64 {nl, nh}, n2;"]
        for unpack, q, n in (
            ("shl.b32 gi, %s, 16;", "ql", "nl"),
            ("and.b32 gi, %s, 0xFFFF0000;", "qh", "nh"),
        ):
            s += [unpack % g, "mov.b32 ga, gi;"] + _expf_scalar("ga")
            s += [
                "add.rn.f32 df, ef, 0f3F800000;",
                "div.rn.f32 %s, 0f3F800000, df;" % q,
                "mul.rn.f32 %s, %s, %s;" % (q, n, q),
            ]
        s += ["cvt.rn.bf16x2.f32 %s, qh, ql;" % out]
    s += ["DONE_${:uid}:"]
    return _asm(s)


# The forward's PTX and constraint strings, one constexpr tuple (Triton
# compares every global a kernel uses on each launch). Every output of these
# multi-step blocks is early-clobber (=&).
_FWD_ASM = tl.constexpr(
    (
        _row_sums_ptx(),
        ",".join(["=&r"] * 4 + ["r"] * 16),
        _gate_ptx(),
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
def _gate(xa, ga, xb, gb, r, wa, wb, gmax):
    return tl.inline_asm_elementwise(
        _FWD_ASM[2],
        _FWD_ASM[3],
        [xa, ga, xb, gb, r, wa, wb, gmax],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _sigmoid(ga, gb, gmax):
    return tl.inline_asm_elementwise(
        _FWD_ASM[4],
        _FWD_ASM[5],
        [ga, gb, gmax],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _combine(xa, xb, r, wa, wb, qla, qha, qlb, qhb):
    return tl.inline_asm_elementwise(
        _FWD_ASM[6],
        _FWD_ASM[7],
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
    # 8 rows per program, rows as 64 int32 (bf16 pairs). SPLIT: the gate's
    # sigmoid by _sigmoid before the row sums' shuffles, the rest by _combine
    # after; else all of it by _gate after. EVICT: the cache eviction policy
    # of x's and the gate's loads.
    BM: tl.constexpr = 8
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    pc = _pair_cols()
    L: tl.constexpr = pc.shape[0]
    shape: tl.constexpr = [BM, L, 2]
    wc = pc[None, :, :]
    W2 = W.to(tl.pointer_type(tl.int32))
    wpa = tl.load(W2 + wc)
    wpb = tl.load(W2 + wc + P // 2)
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
    # each row's first lane stores its rstd from the sum's layout
    lane = tl.arange(0, L)[None, :]
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; @p st.global.b32 [$1], $2; "
        "mov.b32 $0, 0; }",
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
    wa = tl.broadcast_to(wpa, shape)
    wb = tl.broadcast_to(wpb, shape)
    if SPLIT:
        oa, ob = _combine(xa, xb, r, wa, wb, qla, qha, qlb, qhb)
    else:
        oa, ob = _gate(xa, ga, xb, gb, r, wa, wb, gmax)
    if EVEN:
        tl.store(O2 + offs, oa)
        tl.store(O2 + offs + P // 2, ob)
    else:
        tl.store(O2 + offs, oa, mask=m3)
        tl.store(O2 + offs + P // 2, ob, mask=m3)


# The backward's PTX: per call one lane of two rows (elements 0 and 1, the
# halves of every packed f32x2 op) and its 8 columns in order: x, gate and dy
# pairs 0..3 (bf16 pairs of columns 4 c + 2 j and + 1 in half a, then in half
# b), the weight's bf16 pairs 0..3. bf16 x bf16 products (nbw, the weight
# gradient's term, dn) are mul.rn.bf16x2 on a row's pair: exact in fp32, so
# one rounding, as ATen's bf16 multiply.
_BWD_GATE_OUTS = (
    ["s"] + ["gg%d" % k for k in range(4)] + ["dn%d" % k for k in range(4)]
    + ["acc%d" % e for e in range(8)]
)
_BWD_GATE_INS = (
    ["x%d" % k for k in range(4)]
    + ["g%d" % k for k in range(4)]
    + ["dy%d" % k for k in range(4)]
    + ["r"]
    + ["w%d" % k for k in range(4)]
    + ["acc%d" % e for e in range(8)]
)


def _lohi(dst_lo, dst_hi, a, b):
    # f32x2 {low a, low b} and {high a, high b} of bf16 pair registers a, b
    return [
        "shl.b32 u, %s, 16;" % a,
        "shl.b32 v, %s, 16;" % b,
        "mov.b64 %s, {u, v};" % dst_lo,
        "and.b32 u, %s, 0xFFFF0000;" % a,
        "and.b32 v, %s, 0xFFFF0000;" % b,
        "mov.b64 %s, {u, v};" % dst_hi,
    ]


def _bwd_gate_ptx():
    # Outputs: the row dot's lane chain s = fma(xh, dn, s) over the 8
    # columns; grad_gate's bf16 pairs, bf16(((dy * nbw) * (1 - S)) * S); dn's
    # bf16 pairs, bf16(bf16(dy * S) * w); the weight gradient's row-slot sums
    # acc + bf16(bf16(dy * S) * nb), per column. S is the gate's sigmoid,
    # xh = x * rstd, nb = bf16(xh), nbw = bf16(nb * w).
    o, i = _operands(_BWD_GATE_OUTS, _BWD_GATE_INS)
    s = [
        ".reg .pred p;",
        ".reg .b64 R, XL, XH, HL, HH, NL, NH, GL, GH, SL, SH, DL, DH, T, TL, TH;",
        ".reg .b64 A, DNL, DNH, FL, FH, ch, ds, om, gg, S, G;",
        ".reg .b64 t, j, nf, rr, ee, nd, rc, er;",
        ".reg .b64 %s;" % ", ".join(_FWD_CONSTS),
        ".reg .f32 ga, gb, ea, eb, ra, rb, qa, qb, ta, jf, nff, rf, ef, scf, df;",
        ".reg .f32 l0, l1, h0, h1;",
        ".reg .b32 u, v, ja, jb, ji, m, a, nb0, nb1, nw0, nw1, db0, db1, t0, t1;",
        ".reg .b16 y0l, y0h, y1l, y1h, n0l, n0h, n1l, n1h, t0l, t0h, t1l, t1h;",
        ".reg .f32 s0l, s0h, s1l, s1h, c0, c1;",
    ]
    for n, (k, p) in enumerate((k, p) for k in range(4) for p in range(2)):
        s += ["and.b32 a, %s, 0x7FFF7FFF;" % i("g%d" % k, p)]
        s += ["mov.b32 m, a;"] if n == 0 else ["max.u16x2 m, m, a;"]
    # every |g| < 87 (bf16 0x42AE; inf and NaN are above it): the fast path
    s += ["shr.u32 u, m, 16;", "and.b32 m, m, 0xFFFF;", "max.u32 m, m, u;"]
    s += ["setp.lt.u32 p, m, 0x42AE;"]
    s += ["mov.b64 %s, {0f%s, 0f%s};" % (n, v, v) for n, v in _FWD_CONSTS.items()]
    s += ["mov.b64 R, {%s, %s};" % (i("r", 0), i("r", 1)), "@!p bra SLOW_${:uid};"]

    def sig(full, G_, S_):
        return _sigmoid_full(G_, S_) if full else _sigmoid_fast(G_, S_)

    def path(full):
        b = ["mov.b64 ch, 0;"]
        for k in range(4):
            x0, x1 = i("x%d" % k, 0), i("x%d" % k, 1)
            w0, w1 = i("w%d" % k, 0), i("w%d" % k, 1)
            b += _lohi("XL", "XH", x0, x1)
            b += [
                "mul.rn.f32x2 HL, XL, R;",
                "mul.rn.f32x2 HH, XH, R;",
                "mov.b64 {l0, l1}, HL;",
                "mov.b64 {h0, h1}, HH;",
                "cvt.rn.bf16x2.f32 nb0, h0, l0;",
                "cvt.rn.bf16x2.f32 nb1, h1, l1;",
                "mul.rn.bf16x2 nw0, nb0, %s;" % w0,
                "mul.rn.bf16x2 nw1, nb1, %s;" % w1,
            ]
            b += _lohi("GL", "GH", i("g%d" % k, 0), i("g%d" % k, 1))
            b += _lohi("DL", "DH", i("dy%d" % k, 0), i("dy%d" % k, 1))
            b += sig(full, "GL", "SL") + sig(full, "GH", "SH")
            # dy * nbw, both bf16: exact, so an fma with -0 (which adds
            # nothing, signed zeros included) is the product
            b += [
                "mov.b32 {y0l, y0h}, %s;" % i("dy%d" % k, 0),
                "mov.b32 {y1l, y1h}, %s;" % i("dy%d" % k, 1),
                "mov.b32 {n0l, n0h}, nw0;",
                "mov.b32 {n1l, n1h}, nw1;",
                "fma.rn.f32.bf16 s0l, y0l, n0l, 0f80000000;",
                "fma.rn.f32.bf16 s1l, y1l, n1l, 0f80000000;",
                "fma.rn.f32.bf16 s0h, y0h, n0h, 0f80000000;",
                "fma.rn.f32.bf16 s1h, y1h, n1h, 0f80000000;",
                "mov.b64 NL, {s0l, s1l};",
                "mov.b64 NH, {s0h, s1h};",
            ]
            for N, S_, F in (("NL", "SL", "FL"), ("NH", "SH", "FH")):
                b += [
                    "sub.rn.f32x2 om, ONE, %s;" % S_,
                    "mul.rn.f32x2 gg, %s, om;" % N,
                    "mul.rn.f32x2 %s, gg, %s;" % (F, S_),
                ]
            # grad_gate's pairs per row
            b += [
                "mov.b64 {l0, l1}, FL;",
                "mov.b64 {h0, h1}, FH;",
                "cvt.rn.bf16x2.f32 %s, h0, l0;" % o("gg%d" % k, 0),
                "cvt.rn.bf16x2.f32 %s, h1, l1;" % o("gg%d" % k, 1),
                # d_nbw = bf16(dy * S)
                "mul.rn.f32x2 FL, DL, SL;",
                "mul.rn.f32x2 FH, DH, SH;",
                "mov.b64 {l0, l1}, FL;",
                "mov.b64 {h0, h1}, FH;",
                "cvt.rn.bf16x2.f32 db0, h0, l0;",
                "cvt.rn.bf16x2.f32 db1, h1, l1;",
                # the weight gradient's term, bf16(d_nbw * nb), into the slots
                "mul.rn.bf16x2 t0, db0, nb0;",
                "mul.rn.bf16x2 t1, db1, nb1;",
            ]
            # acc + the bf16 term: an add with a bf16 operand, no unpack
            b += ["mov.b32 {t0l, t0h}, t0;", "mov.b32 {t1l, t1h}, t1;"]
            for e, (q0, q1) in ((2 * k, ("t0l", "t1l")), (2 * k + 1, ("t0h", "t1h"))):
                b += [
                    "add.rn.f32.bf16 %s, %s, %s;"
                    % (o("acc%d" % e, 0), q0, i("acc%d" % e, 0)),
                    "add.rn.f32.bf16 %s, %s, %s;"
                    % (o("acc%d" % e, 1), q1, i("acc%d" % e, 1)),
                ]
            # dn = bf16(d_nbw * w), and the row dot's chain over lo, hi
            b += [
                "mul.rn.bf16x2 %s, db0, %s;" % (o("dn%d" % k, 0), w0),
                "mul.rn.bf16x2 %s, db1, %s;" % (o("dn%d" % k, 1), w1),
            ]
            b += _lohi("DNL", "DNH", o("dn%d" % k, 0), o("dn%d" % k, 1))
            b += ["fma.rn.f32x2 ch, HL, DNL, ch;", "fma.rn.f32x2 ch, HH, DNH, ch;"]
        return b + ["mov.b64 {%s, %s}, ch;" % (o("s", 0), o("s", 1))]

    # else the whole call with libdevice's expf and div.rn
    s += path(False) + ["bra DONE_${:uid};", "SLOW_${:uid}:"]
    s += path(True) + ["DONE_${:uid}:"]
    return _asm(s)


_BWD_INPUT_OUTS = ["dx%d" % k for k in range(4)]
_BWD_INPUT_INS = (
    ["x%d" % k for k in range(4)] + ["dn%d" % k for k in range(4)] + ["r", "mean"]
)


def _bwd_input_ptx():
    # Outputs: grad_x's bf16 pairs, bf16(fma(-xh, mean, dn) * rstd).
    o, i = _operands(_BWD_INPUT_OUTS, _BWD_INPUT_INS)
    s = [
        ".reg .b64 R, NM, XL, XH, HL, HH, DNL, DNH, dl, dh;",
        ".reg .f32 ma, mb, l0, l1, h0, h1;",
        ".reg .b32 u, v;",
        "mov.b64 R, {%s, %s};" % (i("r", 0), i("r", 1)),
        "neg.f32 ma, %s;" % i("mean", 0),
        "neg.f32 mb, %s;" % i("mean", 1),
        "mov.b64 NM, {ma, mb};",
    ]
    for k in range(4):
        s += _lohi("XL", "XH", i("x%d" % k, 0), i("x%d" % k, 1))
        s += _lohi("DNL", "DNH", i("dn%d" % k, 0), i("dn%d" % k, 1))
        s += [
            "mul.rn.f32x2 HL, XL, R;",
            "mul.rn.f32x2 HH, XH, R;",
            # fma(-xh, mean, dn) == fma(xh, -mean, dn)
            "fma.rn.f32x2 dl, HL, NM, DNL;",
            "fma.rn.f32x2 dh, HH, NM, DNH;",
            "mul.rn.f32x2 dl, dl, R;",
            "mul.rn.f32x2 dh, dh, R;",
            "mov.b64 {l0, l1}, dl;",
            "mov.b64 {h0, h1}, dh;",
            "cvt.rn.bf16x2.f32 %s, h0, l0;" % o("dx%d" % k, 0),
            "cvt.rn.bf16x2.f32 %s, h1, l1;" % o("dx%d" % k, 1),
        ]
    return _asm(s)


# Outputs early-clobber: both blocks write outputs before reading their last
# inputs.
_BWD_ASM = tl.constexpr(
    (
        _bwd_gate_ptx(),
        _pairs(
            ["=&f"] + ["=&r"] * 8 + ["=&f"] * 8
            + ["r"] * 12 + ["f"] + ["r"] * 4 + ["f"] * 8
        ),
        _bwd_input_ptx(),
        _pairs(["=&r"] * 4 + ["r"] * 8 + ["f"] * 2),
        # One thread of the program asks L2 for nbytes at ptr (16-byte
        # aligned, a multiple of 16 bytes), without waiting.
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
        dtype=(tl.float32,) + (tl.int32,) * 8 + (tl.float32,) * 8,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _bwd_input(args):
    return tl.inline_asm_elementwise(
        _BWD_ASM[2], _BWD_ASM[3], args, dtype=(tl.int32,) * 4, is_pure=True, pack=2
    )


@triton.jit
def _bwd_tile(
    X2, G2, D2, DX2, DG2, RSTD, rows, M, w0, w1, w2, w3, a0, a1, a2, a3, a4, a5, a6, a7
):
    # rows [BM]: their gradients, and the weight gradient's terms added into
    # their row slots a0..a7 ([BM, 16 lanes] per column 4 c + e)
    P: tl.constexpr = 64
    pc = _pair_cols()
    BM: tl.constexpr = rows.shape[0]
    L: tl.constexpr = pc.shape[0]
    m3 = (rows < M)[:, None, None]
    offs = rows[:, None, None] * P + pc[None, :, :]
    rp = RSTD + rows[:, None, None] + pc[None, :, :] * 0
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
    s, gg0, gg1, gg2, gg3, n0, n1, n2, n3, a0, a1, a2, a3, a4, a5, a6, a7 = _bwd_gate(
        [x0, x1, x2, x3, g0, g1, g2, g3, d0, d1, d2, d3, r, w0, w1, w2, w3]
        + [a0, a1, a2, a3, a4, a5, a6, a7]
    )
    tl.store(DG2 + offs, tl.join(gg0, gg1), mask=m3)
    tl.store(DG2 + offs + P // 2, tl.join(gg2, gg3), mask=m3)
    mean = _over_v(tl.sum(s, axis=1, keep_dims=True))
    dx0, dx1, dx2, dx3 = _bwd_input(
        [x0, x1, x2, x3, n0, n1, n2, n3, r, tl.broadcast_to(mean, [BM, L])]
    )
    tl.store(DX2 + offs, tl.join(dx0, dx1), mask=m3)
    tl.store(DX2 + offs + P // 2, tl.join(dx2, dx3), mask=m3)
    return a0, a1, a2, a3, a4, a5, a6, a7


@triton.jit
def _cat_rows(a, b):
    # [R, L], [R, L] -> [2 R, L]: a's rows, then b's
    R: tl.constexpr = a.shape[0]
    L: tl.constexpr = a.shape[1]
    return tl.reshape(tl.permute(tl.join(a, b), (2, 0, 1)), [2 * R, L])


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
    CU,
    C,
    TILES: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    # Program c: ATen's block c of the weight gradient's column sum, with
    # Y = 4 warps along the rows (module docstring). Its warp y adds rows
    # (c + k C) 4 + y, the k-th into accumulator k % 4: row slot (k % 4) 4 + y
    # of the [16, 16 lanes] slots here, 16 rows (k = 4 i .. 4 i + 3) an
    # iteration, as one tile (TILES = 1) or two of 8 rows (slots k % 4 = 0, 1,
    # then 2, 3; fewer registers live at a time). Every asm operand is in the
    # bf16 pairs' layout split by pair, which keeps tl.sum's halving tree over
    # the lanes.
    Y: tl.constexpr = 4
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    R: tl.constexpr = 4 * Y // TILES
    c = tl.program_id(0)
    pc = _pair_cols()
    L: tl.constexpr = pc.shape[0]
    sh: tl.constexpr = [R, L, 2]
    wc = pc[None, :, :]
    W2 = W.to(tl.pointer_type(tl.int32))
    w0, w1 = tl.split(tl.broadcast_to(tl.load(W2 + wc), sh))
    w2, w3 = tl.split(tl.broadcast_to(tl.load(W2 + wc + P // 2), sh))
    z = tl.zeros([R, L], tl.float32)
    p0, p1, p2, p3, p4, p5, p6, p7 = z, z, z, z, z, z, z, z
    if TILES == 2:
        q0, q1, q2, q3, q4, q5, q6, q7 = z, z, z, z, z, z, z, z
    X2 = X.to(tl.pointer_type(tl.int32))
    G2 = G.to(tl.pointer_type(tl.int32))
    D2 = DY.to(tl.pointer_type(tl.int32))
    DX2 = DX.to(tl.pointer_type(tl.int32))
    DG2 = DG.to(tl.pointer_type(tl.int32))
    r_ = tl.arange(0, R)
    # Plain range: a pipelined tl.range loads through shared memory into
    # layouts that can split a row's 16 lanes across warps.
    for k0 in range(c, tl.cdiv(M, Y), 4 * C):
        if PREFETCH:
            # the next iteration's 4 groups of Y rows into L2 (whole groups)
            for jj in tl.static_range(4):
                grp = k0 + (4 + jj) * C
                if (grp + 1) * Y <= M:
                    nxt = grp.to(tl.int64) * (Y * N)
                    _prefetch_l2(X + nxt, Y * N * 2)
                    _prefetch_l2(G + nxt, Y * N * 2)
                    _prefetch_l2(DY + nxt, Y * N * 2)
        # int32 indices: a row piece is under 2**31 bytes (row_pieces)
        rows = (k0 + (r_ // Y) * C) * Y + r_ % Y
        p0, p1, p2, p3, p4, p5, p6, p7 = _bwd_tile(
            X2, G2, D2, DX2, DG2, RSTD, rows, M, w0, w1, w2, w3,
            p0, p1, p2, p3, p4, p5, p6, p7,
        )
        if TILES == 2:
            q0, q1, q2, q3, q4, q5, q6, q7 = _bwd_tile(
                X2, G2, D2, DX2, DG2, RSTD, rows + 2 * C * Y, M, w0, w1, w2, w3,
                q0, q1, q2, q3, q4, q5, q6, q7,
            )
    if TILES == 2:
        p0 = _cat_rows(p0, q0)
        p1 = _cat_rows(p1, q1)
        p2 = _cat_rows(p2, q2)
        p3 = _cat_rows(p3, q3)
        p4 = _cat_rows(p4, q4)
        p5 = _cat_rows(p5, q5)
        p6 = _cat_rows(p6, q6)
        p7 = _cat_rows(p7, q7)
    # [16, 64] per half, column 4 c + e (tl.join stacks as the minor dim)
    acc0 = tl.reshape(tl.join(tl.join(p0, p2), tl.join(p1, p3)), [4 * Y, N // 2])
    acc1 = tl.reshape(tl.join(tl.join(p4, p6), tl.join(p5, p7)), [4 * Y, N // 2])
    # PART [128, 4, CU]: column n's blocks c = 4 u + y' at (n, y', u)
    cc = tl.arange(0, N // 2)
    base = PART + (c % 4) * CU + c // 4
    tl.store(base + cc * 4 * CU, _block_fold(acc0, Y))
    tl.store(base + (cc + N // 2) * 4 * CU, _block_fold(acc1, Y))


@triton.jit
def _bwd_half(x, g, dy, r3, w, m3):
    # one half of the rows: (xh, dn, grad_gate, the weight gradient's term)
    xh = x * r3
    s = sigmoid_rn(g)
    nb = xh.to(tl.bfloat16).to(tl.float32)
    nbw = (nb * w).to(tl.bfloat16).to(tl.float32)
    grad_gate = ((dy * nbw) * (1.0 - s)) * s
    d_nbw = (dy * s).to(tl.bfloat16).to(tl.float32)
    term = tl.where(m3, (d_nbw * nb).to(tl.bfloat16).to(tl.float32), 0.0)
    dn = (d_nbw * w).to(tl.bfloat16).to(tl.float32)
    return xh, dn, grad_gate, term


@triton.jit
def _block_fold(acc, Y: tl.constexpr):
    # acc: [4 Y, 64], row i Y + y holding warp y's accumulator i -> [64]: each
    # warp's ((a0 + a1) + a2) + a3, then the block's warps by halving offsets,
    # (t0 + t2) + (t1 + t3).
    u = tl.permute(tl.reshape(acc, [2, 2, Y, 64]), (2, 3, 0, 1))  # [Y, 64, i // 2, i % 2]
    even, odd = tl.split(u)
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    t = ((a0 + a1) + a2) + a3  # [Y, 64]
    if Y == 1:
        return tl.reshape(t, [64])
    else:
        tl.static_assert(Y == 4)
        v = tl.permute(tl.reshape(t, [2, 2, 64]), (2, 0, 1))  # [64, y // 2, y % 2]
        lo, hi = tl.split(v)
        t0, t2 = tl.split(lo)
        t1, t3 = tl.split(hi)
        return (t0 + t2) + (t1 + t3)


@triton.jit
def _backward_small_kernel(X, G, W, DY, RSTD, DX, DG, PART, M, CU, C, Y: tl.constexpr):
    # Program c: ATen's block c in the weight gradient's column sum (module
    # docstring). Its warp y adds rows (c + k C) Y + y, the k-th into
    # accumulator k % 4: row (k % 4) Y + y of each [4 Y, 16, 4] half here.
    N: tl.constexpr = 128
    BM: tl.constexpr = 4 * Y
    c = tl.program_id(0)
    r = tl.arange(0, BM)
    cols = _half_cols()[None, :, :]
    z = tl.zeros([BM, _LANES, _VEC], tl.float32)
    w0 = tl.load(W + cols).to(tl.float32) + z
    w1 = tl.load(W + cols + N // 2).to(tl.float32) + z
    acc0 = z
    acc1 = z
    # Plain range: a pipelined tl.range loads through shared memory into
    # layouts that can split a row's 16 lanes across warps, and tl.sum's tree
    # then isn't the halving tree.
    for k0 in range(c, tl.cdiv(M, Y), 4 * C):
        rows = ((k0 + (r // Y) * C) * Y + r % Y).to(tl.int64)
        rmask = rows < M
        m3 = rmask[:, None, None]
        offs = rows[:, None, None] * N + cols
        x0 = tl.load(X + offs, mask=m3, other=0.0).to(tl.float32)
        x1 = tl.load(X + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
        g0 = tl.load(G + offs, mask=m3, other=0.0).to(tl.float32)
        g1 = tl.load(G + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
        dy0 = tl.load(DY + offs, mask=m3, other=0.0).to(tl.float32)
        dy1 = tl.load(DY + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
        r3 = tl.load(RSTD + rows, mask=rmask, other=0.0)[:, None, None]
        xh0, dn0, gg0, t0 = _bwd_half(x0, g0, dy0, r3, w0, m3)
        xh1, dn1, gg1, t1 = _bwd_half(x1, g1, dy1, r3, w1, m3)
        tl.store(DG + offs, gg0.to(DG.dtype.element_ty), mask=m3)
        tl.store(DG + offs + N // 2, gg1.to(DG.dtype.element_ty), mask=m3)
        acc0 += t0
        acc1 += t1
        mean = _over_v(_row_dot2(xh0, xh1, dn0, dn1, BM))
        m3d = mean[:, None, None]
        tl.store(DX + offs, (tl.fma(-xh0, m3d, dn0) * r3).to(DX.dtype.element_ty), mask=m3)
        tl.store(
            DX + offs + N // 2,
            (tl.fma(-xh1, m3d, dn1) * r3).to(DX.dtype.element_ty),
            mask=m3,
        )
    # PART [128, 4, CU]: column n's blocks c = 4 u + y' at (n, y', u)
    cc = tl.arange(0, N // 2)
    base = PART + (c % 4) * CU + c // 4
    tl.store(base + cc * 4 * CU, _block_fold(tl.reshape(acc0, [BM, N // 2]), Y))
    tl.store(
        base + (cc + N // 2) * 4 * CU,
        _block_fold(tl.reshape(acc1, [BM, N // 2]), Y),
    )


@triton.jit
def _reduce_blocks_kernel(
    PART, OUT, CU, CB: tl.constexpr, U: tl.constexpr, NS: tl.constexpr
):
    # Columns [CB * pid, CB * (pid + 1)) of the blocks' sums, PART [128, 4,
    # CU] (zero past C): warp y' adds blocks y', y' + 4, ... from +0, then
    # (s0 + s2) + (s1 + s3). With C = 1 that is the one block's sum (+0 adds
    # leave it unchanged). One lane per (column, y'), 4 U blocks an iteration,
    # added in order.
    L: tl.constexpr = 4 * CB
    base = (tl.program_id(0) * L + tl.arange(0, L)) * CU
    s = tl.zeros([L], tl.float32)
    for u0 in tl.range(0, CU, 4 * U, num_stages=NS):
        for u in tl.static_range(U):
            v = tl.load(PART + base[:, None] + (u0 + 4 * u) + tl.arange(0, 4)[None, :])
            even, odd = tl.split(tl.reshape(v, [L, 2, 2]))
            v0, v2 = tl.split(even)
            v1, v3 = tl.split(odd)
            s = (((s + v0) + v1) + v2) + v3
    even, odd = tl.split(tl.reshape(s, [CB, 2, 2]))  # [column, y' // 2]
    s0, s2 = tl.split(even)
    s1, s3 = tl.split(odd)
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    tl.store(OUT + cols, ((s0 + s2) + (s1 + s3)).to(OUT.dtype.element_ty))


# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own.
_LAUNCH = dict(enable_fp_fusion=False)
# The block-sum kernel: 4 CB lanes (one warp) per program, 4 U blocks per
# iteration (tuned at 4k and 64k tokens).
_SUM_CB = 4
_SUM_U = 16


def covers(x_THV, gate_THV, weight_V) -> bool:
    """Whether these kernels take the inputs: bf16 x and gate of one shape
    [T, H, 128] with at least one row, x contiguous, and a bf16 weight [128].
    Native's bits for other x layouts aren't checked."""
    return (
        x_THV.dtype == torch.bfloat16
        and gate_THV.dtype == torch.bfloat16
        and weight_V.dtype in (torch.bfloat16,)
        and x_THV.dim() == 3
        and x_THV.shape == gate_THV.shape
        and x_THV.shape[-1] == V
        and tuple(weight_V.shape) == (V,)
        and x_THV.numel() > 0
        and x_THV.is_contiguous()
    )


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t``, or a copy of it if it isn't 4-byte aligned: the forward loads
    bf16 pairs as int32 (a misaligned tensor faulted the kernel)."""
    return t.clone() if t.data_ptr() % 4 else t


_FWD_ROWS = 8  # rows per forward program


def _forward_config(num_rows):
    """The forward's launch for ``num_rows`` rows: (warps, maxnreg, SPLIT,
    eviction policy of x's and the gate's loads), sigmoid_gated_rmsnorm's
    (same kernel structure and sizes). None of it changes the bits.

    - x and the gate are read once: evicting them first keeps the output in
      L2 at RL's token counts; from 2**20 rows, where it no longer fits, the
      loads take no hint.
    - SPLIT (the gate's sigmoid before the row sums' shuffles) from 4096 rows.
    - From 2**19 rows, a warp per program (4 rows per thread): more of a
      warp's loads in flight.
    """
    if num_rows < 4096:
        return 2, None, False, "evict_first"
    if num_rows < 2**19:
        return 2, None, True, "evict_first"
    return 1, None, False, "evict_first" if num_rows < 2**20 else ""


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    x_THV = _aligned(x_THV.contiguous())
    gate_THV = _aligned(gate_THV.contiguous())
    weight_V = _aligned(weight_V.contiguous())
    num_rows = x_THV.numel() // V
    out_THV = torch.empty_like(x_THV)
    rstd_M = torch.empty(num_rows, device=x_THV.device, dtype=torch.float32)
    warps, maxnreg, split, evict = _forward_config(num_rows)
    grid = triton.cdiv(num_rows, _FWD_ROWS)
    _forward_kernel[(grid,)](
        x_THV,
        gate_THV,
        weight_V,
        out_THV,
        rstd_M,
        eps,
        num_rows,
        EVEN=num_rows % _FWD_ROWS == 0,
        OFF32=grid * _FWD_ROWS * (V // 2) < 2**31,
        SPLIT=split,
        EVICT=evict,
        num_warps=warps,
        maxnreg=maxnreg,
        **_LAUNCH,
    )
    return out_THV, rstd_M


def _backward_config(num_rows):
    """The backward's launch for a row piece of ``num_rows`` rows (ATen's
    4 warps along the rows): (TILES, maxnreg). Both take 2 warps per program
    and change no bits.

    - Below 2**20 rows, two tiles of 8 rows an iteration at 128 registers
      (8 programs per SM): 2-6% less than one tile right after GEMMs.
    - From 2**20 rows, one tile of 16 (4 rows per thread, ptxas's ~168
      registers, 6 programs per SM): more bytes in flight, 3-9% less than two
      tiles after an L2 flush.
    """
    if num_rows < 2**20:
        return 2, 128
    return 1, None


def backward(grad_THV, x_THV, gate_THV, weight_V, rstd_M):
    """``x``'s, the gate's and the weight's gradients."""
    # the kernels load bf16 pairs as int32: 4-byte aligned rows
    x_MV = _aligned(x_THV.contiguous()).view(-1, V)
    gate_MV = _aligned(gate_THV.contiguous()).view(-1, V)
    grad_MV = _aligned(grad_THV.contiguous()).view(-1, V)
    weight_V = _aligned(weight_V.contiguous())
    num_rows = x_MV.shape[0]
    grad_x_MV = torch.empty_like(x_MV)
    grad_gate_MV = torch.empty_like(x_MV)
    # ATen's sum of the bf16 product over rows (column_sum_order): its row
    # pieces, and per piece its warps and CTAs along the rows.
    segments = row_pieces(num_rows, V, element_size=2)
    grad_weight_V = None
    for row0, rows in segments:
        warps, blocks, _ = column_sum_config(rows, V, x_MV.device)
        # The block-sum kernel's lanes read 4 U blocks of a column's y' at a
        # time; the padding past C is zero.
        cu = triton.cdiv(triton.cdiv(blocks, 4), 4 * _SUM_U) * 4 * _SUM_U
        part = torch.zeros(V, 4, cu, device=x_MV.device, dtype=torch.float32)
        end = row0 + rows
        tensors = (
            x_MV[row0:end],
            gate_MV[row0:end],
            weight_V,
            grad_MV[row0:end],
            rstd_M[row0:end],
            grad_x_MV[row0:end],
            grad_gate_MV[row0:end],
            part,
        )
        if warps == 4:
            tiles, maxnreg = _backward_config(rows)
            _backward_kernel[(blocks,)](
                *tensors,
                rows,
                cu,
                blocks,
                TILES=tiles,
                # the L2 prefetch takes 16-byte aligned groups of rows
                PREFETCH=all(
                    t.data_ptr() % 16 == 0
                    for t in (x_MV[row0:end], gate_MV[row0:end], grad_MV[row0:end])
                ),
                num_warps=2,
                maxnreg=maxnreg,
                **_LAUNCH,
            )
        else:
            # fewer than 64 rows: one thread adds them all (Y = 1)
            _backward_small_kernel[(blocks,)](
                *tensors,
                rows,
                cu,
                blocks,
                Y=warps,
                num_warps=2,
                **_LAUNCH,
            )
        # One segment: cast to the weight's dtype in the kernel. Several: ATen
        # adds their fp32 sums in row order.
        out_dtype = weight_V.dtype if len(segments) == 1 else torch.float32
        segment_V = torch.empty(V, device=x_MV.device, dtype=out_dtype)
        _reduce_blocks_kernel[(V // _SUM_CB,)](
            part,
            segment_V,
            cu,
            CB=_SUM_CB,
            U=_SUM_U,
            NS=3,
            num_warps=1,
            **_LAUNCH,
        )
        grad_weight_V = (
            segment_V if grad_weight_V is None else grad_weight_V + segment_V
        )
    return (
        grad_x_MV.view(x_THV.shape),
        grad_gate_MV.view(x_THV.shape),
        grad_weight_V.to(weight_V.dtype),
    )
