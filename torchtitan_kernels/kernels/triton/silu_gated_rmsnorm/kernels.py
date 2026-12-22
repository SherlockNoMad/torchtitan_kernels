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
  ``grad_x = bf16(fma(-(x * rstd), mean, dn * w) * rstd)``. ``silu(g)`` and
  ``s`` share one ``expf`` and one reciprocal (``exact_div``'s fast path).
- Weight gradient: the fused kernel's (``rmsnorm_order``): a persistent grid
  of ``min(M, 16 * SMs)`` blocks over the M = T * H rows; block ``b`` walks
  8-row tiles ``b``, ``b + blocks``, ...; each of its 8 row slots accumulates
  ``fma(dn, x * rstd, acc)`` over its rows, and the slots add in order 0..7
  into the block's partial. A program runs two blocks side by side (their
  tiles of one step are 16 consecutive rows), which changes which thread adds
  what, not the order. ``reduce_rows_kernel`` sums the partials per column;
  ``grad_weight`` is that, cast to the weight's dtype.

Each thread holds one lane of a row: its 8 columns, as bf16 pairs, so the
lane's fma chains run in its registers and a row's 16 lanes combine by
shuffles. A token-minor ``x`` is read in place by the forward (along the
tokens, then transposed in shared memory) and copied to contiguous for the
backward, whose row tiles are native's.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.exact_div import (
    _asm,
    _consts,
    _expf_pair,
    _expf_scalar,
    silu_gate_bf16,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    forward_lanes,
    reduce_rows_kernel,
    reduce_rows_layout,
    rsqrt_approx_ftz,
    split8,
    vector_width,
    weight_grad_programs,
)

V = 128  # the head dim every model normalizes (MODEL_DIMS)
_VEC = tl.constexpr(vector_width(4))  # fp32 elements per 16-byte vector
_LANES = tl.constexpr(forward_lanes(V))
_P = 4  # bf16 gate pairs per _silu_sigmoid call


@triton.jit
def _half_cols():
    # [16, 4]: lane c's vector in one half of a row, columns 4 c + e
    return tl.arange(0, _LANES)[:, None] * _VEC + tl.arange(0, _VEC)[None, :]


@triton.jit
def _pair_cols():
    # [16, 2]: lane c's bf16 pairs in one half of a row, int32 index 2 c + j
    # (columns 4 c + 2 j and 4 c + 2 j + 1)
    return tl.arange(0, _LANES)[:, None] * 2 + tl.arange(0, 2)[None, :]


@triton.jit
def _unpack(p):
    # int32 holding two bf16 -> (low, high) as fp32
    return (p << 16).to(tl.float32, bitcast=True), (p & -65536).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _chain_pairs(lo, hi, s):
    # s = fma(a, a, s) over a lane's 4 columns of one half, in column order
    lo0, lo1 = tl.split(lo)
    hi0, hi1 = tl.split(hi)
    s = tl.fma(lo0, lo0, s)
    s = tl.fma(hi0, hi0, s)
    s = tl.fma(lo1, lo1, s)
    return tl.fma(hi1, hi1, s)


@triton.jit
def _forward_kernel(
    X, G, W, OUT, RSTD, eps, M, T, H, BM: tl.constexpr, TOKEN_MINOR: tl.constexpr
):
    # Rows of 64 bf16 pairs (int32); lane c holds pairs 2 c + j of each half.
    # Every global load is issued before the first use of any of them.
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    pc = _pair_cols()
    wc = (2 * pc)[None, :, :]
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
        offs = rows[:, None, None] * P + pc[None, :, :]
        xoffs = h * N * T + _half_cols()[None, :, :] * T + t[:, None, None]
        x0 = tl.load(X + xoffs, mask=m3, other=0.0)
        x1 = tl.load(X + xoffs + (N // 2) * T, mask=m3, other=0.0)
    else:
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        rmask = rows < M
        m3 = rmask[:, None, None]
        offs = rows[:, None, None] * P + pc[None, :, :]
        X2 = X.to(tl.pointer_type(tl.int32))
        xa = tl.load(X2 + offs, mask=m3, other=0)
        xb = tl.load(X2 + offs + P // 2, mask=m3, other=0)
    ga = tl.load(G2 + offs, mask=m3, other=0)
    gb = tl.load(G2 + offs + P // 2, mask=m3, other=0)
    # -w at each pair's low and high columns
    nwal = -tl.load(W + wc).to(tl.float32)
    nwah = -tl.load(W + wc + 1).to(tl.float32)
    nwbl = -tl.load(W + wc + P).to(tl.float32)
    nwbh = -tl.load(W + wc + P + 1).to(tl.float32)
    if TOKEN_MINOR:
        xal, xah = tl.split(tl.reshape(x0.to(tl.float32), [BM, _LANES, 2, 2]))
        xbl, xbh = tl.split(tl.reshape(x1.to(tl.float32), [BM, _LANES, 2, 2]))
    else:
        xal, xah = _unpack(xa)
        xbl, xbh = _unpack(xb)
    s = _chain_pairs(xal, xah, tl.zeros([BM, _LANES], tl.float32))
    s = _chain_pairs(xbl, xbh, s)
    rstd = rsqrt_approx_ftz(
        tl.math.div_rn(tl.sum(s, axis=1), tl.full([BM], N, tl.float32)) + eps
    )
    # one lane of each row stores its rstd (from the lanes' layout as is)
    lane0 = (tl.arange(0, _LANES) == 0)[None, :]
    tl.store(
        tl.broadcast_to(RSTD + rows[:, None], [BM, _LANES]),
        tl.broadcast_to(rstd[:, None], [BM, _LANES]),
        mask=rmask[:, None] & lane0,
    )
    r3 = rstd[:, None, None]
    # out = bf16(((x * rstd) * w) * silu(g)) from -((x * rstd) * w)
    oa, ob = silu_gate_bf16(
        (xal * r3) * nwal,
        (xah * r3) * nwah,
        ga,
        (xbl * r3) * nwbl,
        (xbh * r3) * nwbh,
        gb,
    )
    tl.store(O2 + offs, oa, mask=m3)
    tl.store(O2 + offs + P // 2, ob, mask=m3)


def _silu_sigmoid_ptx():
    # Outputs: silu of the low and high gates of each pair ($0.., $_P..), then
    # their sigmoid ($2 _P.., $3 _P..); inputs: _P int32 bf16 gate pairs, then
    # the same gates as fp32, low ($5 _P..) and high ($6 _P..).
    def out(k, p):
        return "$%d" % (k * _P + p)

    def inp(k, p):
        return "$%d" % ((4 + k) * _P + p)

    s = [
        ".reg .pred p;",
        ".reg .b64 gx, t, j, nf, r, ee, sc, d, nd, r0, er, r1, q0, q, PZERO;",
        ".reg .b64 NC1, HALF, C252, MAGIC, K127, NL2E, NL2ELO, ONE, NEG1;",
        ".reg .f32 ra, rb, ea, eb, da, db, ta, jf, nff, rf, ef, scf, df;",
        ".reg .b32 ja, jb, ji, a, m, mn, mh;",
        "mov.b64 PZERO, 0;",
    ]
    s += _consts(["NC1", "HALF", "C252", "MAGIC", "K127", "NL2E", "NL2ELO"])
    s += _consts(["ONE", "NEG1"])
    for p in range(_P):
        # |g| as bf16 bits, the max and min over the call (NaN is the largest)
        s += ["and.b32 a, %s, 0x7FFF7FFF;" % inp(0, p)]
        if p == 0:
            s += ["mov.b32 m, a;", "mov.b32 mn, a;"]
        else:
            s += ["max.u16x2 m, m, a;", "min.u16x2 mn, mn, a;"]
        s += ["mov.b64 gx, {%s, %s};" % (inp(1, p), inp(2, p))] + _expf_pair()
        # d = 1 + expf(-g); div.rn's fast path for 1 / d and g / d, sharing
        # the reciprocal's Newton step
        s += [
            "add.rn.f32x2 d, ee, ONE;",
            "mov.b64 {da, db}, d;",
            "rcp.approx.ftz.f32 ra, da;",
            "rcp.approx.ftz.f32 rb, db;",
            "mov.b64 r0, {ra, rb};",
            "mul.rn.f32x2 nd, d, NEG1;",
            "fma.rn.f32x2 er, nd, r0, ONE;",
            "fma.rn.f32x2 r1, r0, er, r0;",
            "fma.rn.f32x2 er, nd, r1, ONE;",
            "fma.rn.f32x2 q, r1, er, r1;",
            "mov.b64 {%s, %s}, q;" % (out(2, p), out(3, p)),
            "fma.rn.f32x2 q0, r1, gx, PZERO;",
            "fma.rn.f32x2 er, nd, q0, gx;",
            "fma.rn.f32x2 q, r1, er, q0;",
            "mov.b64 {%s, %s}, q;" % (out(0, p), out(1, p)),
        ]
    # all 2**-100 <= |g| < 87 (bf16 bits 0x0D80, 0x42AE; NaN fails): the fast
    # paths are exact and expf's .sat is a no-op
    s += [
        "shr.b32 mh, m, 16;",
        "and.b32 m, m, 0xFFFF;",
        "max.u32 m, m, mh;",
        "shr.b32 mh, mn, 16;",
        "and.b32 mn, mn, 0xFFFF;",
        "min.u32 mn, mn, mh;",
        "setp.lt.u32 p, m, 0x42AE;",
        "setp.ge.and.u32 p, mn, 0x0D80, p;",
        "@p bra DONE_${:uid};",
    ]
    for p in range(_P):
        for k in range(2):
            g = inp(1 + k, p)
            s += _expf_scalar(g)
            s += [
                "add.rn.f32 df, ef, 0f3F800000;",
                "div.rn.f32 %s, %s, df;" % (out(k, p), g),
                "div.rn.f32 %s, 0f3F800000, df;" % out(2 + k, p),
            ]
    return _asm(s + ["DONE_${:uid}:"])


_SILU_SIGMOID = tl.constexpr(_silu_sigmoid_ptx())
_SILU_SIGMOID_CONSTRAINTS = tl.constexpr(
    ",".join(["=f"] * (4 * _P) + ["r"] * _P + ["f"] * (2 * _P))
)
_SILU_SIGMOID_PACK = tl.constexpr(_P)


@triton.jit
def _silu_sigmoid(g, gl, gh):
    """ATen's fp32 SiLU and sigmoid, ``div.rn(g, 1 + expf(-g))`` and
    ``div.rn(1, 1 + expf(-g))``, of int32 bf16 gate pairs ``g`` (``gl``,
    ``gh``: its low and high gates as fp32): (silu low, silu high, sigmoid
    low, sigmoid high). ``exact_div``'s expf and division fast path, packed two
    elements per instruction, one expf and one reciprocal per element;
    ``expf`` with ``.sat`` and ``div.rn`` for the call's 8 elements if any is
    outside the fast paths' exact range."""
    return tl.inline_asm_elementwise(
        _SILU_SIGMOID,
        _SILU_SIGMOID_CONSTRAINTS,
        [g, gl, gh],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=_SILU_SIGMOID_PACK,
    )


@triton.jit
def _pack(lo, hi):
    # (lo, hi) fp32 -> int32 of bf16(lo) (low half) and bf16(hi)
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        [lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _grads(x, g, dy, silu, sig, w, rstd):
    # One element of each pair: (x * rstd, dn = dy * silu(g), grad_gate,
    # dn * w), as native rounds them; nvcc contracts ATen's SiLU backward's
    # 1 + g * (1 - s).
    xh = x * rstd
    dn = dy * silu
    ds = dy * (xh * w)
    one = tl.full(g.shape, 1.0, tl.float32)
    dg = (ds * sig) * tl.fma(g, 1.0 - sig, one)
    return xh, dn, dg, dn * w


@triton.jit
def _chain_dot(al, ah, bl, bh, cal, cah, cbl, cbh, s):
    # s = fma(a, c, s) over a lane's 8 columns, in column order: half a's
    # pairs (low, high), then half b's
    al0, al1 = tl.split(al)
    ah0, ah1 = tl.split(ah)
    bl0, bl1 = tl.split(bl)
    bh0, bh1 = tl.split(bh)
    cal0, cal1 = tl.split(cal)
    cah0, cah1 = tl.split(cah)
    cbl0, cbl1 = tl.split(cbl)
    cbh0, cbh1 = tl.split(cbh)
    s = tl.fma(al0, cal0, s)
    s = tl.fma(ah0, cah0, s)
    s = tl.fma(al1, cal1, s)
    s = tl.fma(ah1, cah1, s)
    s = tl.fma(bl0, cbl0, s)
    s = tl.fma(bh0, cbh0, s)
    s = tl.fma(bl1, cbl1, s)
    return tl.fma(bh1, cbh1, s)


@triton.jit
def _slot_sum(acc, K: tl.constexpr):
    # [8 K, 16, 2] -> [K, 16, 2]: each block's 8 row slots added in order
    t = tl.reshape(tl.permute(tl.reshape(acc, [K, 8, 32]), (0, 2, 1)), [K, 32, 8])
    r0, r1, r2, r3, r4, r5, r6, r7 = split8(t, K, 32)
    return tl.reshape(((((((r0 + r1) + r2) + r3) + r4) + r5) + r6) + r7, [K, 16, 2])


@triton.jit
def _backward_kernel(X, G, W, DY, RSTD, DX, DG, PART, M, NPROG, K: tl.constexpr):
    # Program p runs native's backward blocks b = p K + k, k < K, side by
    # side: their row tiles of one step are 8 K consecutive rows, and each
    # block keeps its own 8 row slots of the weight gradient (see the module
    # docstring).
    P: tl.constexpr = 64  # int32 pairs per row
    R: tl.constexpr = 8 * K
    pc = _pair_cols()
    wc = (2 * pc)[None, :, :]
    wal = tl.load(W + wc).to(tl.float32)
    wah = tl.load(W + wc + 1).to(tl.float32)
    wbl = tl.load(W + wc + P).to(tl.float32)
    wbh = tl.load(W + wc + P + 1).to(tl.float32)
    X2 = X.to(tl.pointer_type(tl.int32))
    G2 = G.to(tl.pointer_type(tl.int32))
    DY2 = DY.to(tl.pointer_type(tl.int32))
    DX2 = DX.to(tl.pointer_type(tl.int32))
    DG2 = DG.to(tl.pointer_type(tl.int32))
    b0 = tl.program_id(0) * K
    slot = tl.arange(0, R)
    # blocks past NPROG (when K doesn't divide it) take no rows
    bmask = b0 + slot // 8 < NPROG
    acc_al = tl.zeros([R, _LANES, 2], tl.float32)
    acc_ah = tl.zeros([R, _LANES, 2], tl.float32)
    acc_bl = tl.zeros([R, _LANES, 2], tl.float32)
    acc_bh = tl.zeros([R, _LANES, 2], tl.float32)
    rows = b0.to(tl.int64) * 8 + slot
    # block b's tiles are b, b + NPROG, ...: the first block has the most
    for _ in range(tl.cdiv(tl.cdiv(M, 8) - b0, NPROG)):
        rmask = bmask & (rows < M)
        m3 = rmask[:, None, None]
        offs = rows[:, None, None] * P + pc[None, :, :]
        xa = tl.load(X2 + offs, mask=m3, other=0)
        xb = tl.load(X2 + offs + P // 2, mask=m3, other=0)
        ga = tl.load(G2 + offs, mask=m3, other=0)
        gb = tl.load(G2 + offs + P // 2, mask=m3, other=0)
        dya = tl.load(DY2 + offs, mask=m3, other=0)
        dyb = tl.load(DY2 + offs + P // 2, mask=m3, other=0)
        rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)[:, None, None]
        xal, xah = _unpack(xa)
        xbl, xbh = _unpack(xb)
        gal, gah = _unpack(ga)
        gbl, gbh = _unpack(gb)
        dyal, dyah = _unpack(dya)
        dybl, dybh = _unpack(dyb)
        sal, sah, qal, qah = _silu_sigmoid(ga, gal, gah)
        sbl, sbh, qbl, qbh = _silu_sigmoid(gb, gbl, gbh)
        xhal, dnal, dgal, wdal = _grads(xal, gal, dyal, sal, qal, wal, rstd)
        xhah, dnah, dgah, wdah = _grads(xah, gah, dyah, sah, qah, wah, rstd)
        xhbl, dnbl, dgbl, wdbl = _grads(xbl, gbl, dybl, sbl, qbl, wbl, rstd)
        xhbh, dnbh, dgbh, wdbh = _grads(xbh, gbh, dybh, sbh, qbh, wbh, rstd)
        tl.store(DG2 + offs, _pack(dgal, dgah), mask=m3)
        tl.store(DG2 + offs + P // 2, _pack(dgbl, dgbh), mask=m3)
        # Rows past M add fma(0, 0, acc) == acc (acc starts at +0 and stays
        # off -0).
        acc_al = tl.fma(dnal, xhal, acc_al)
        acc_ah = tl.fma(dnah, xhah, acc_ah)
        acc_bl = tl.fma(dnbl, xhbl, acc_bl)
        acc_bh = tl.fma(dnbh, xhbh, acc_bh)
        # The input gradient's dot over each row's 16 lanes (one per thread):
        # the lane's fma chain, then a halving tree.
        s = tl.zeros([R, _LANES], tl.float32)
        s = _chain_dot(xhal, xhah, xhbl, xhbh, wdal, wdah, wdbl, wdbh, s)
        # div.rn(s, 128): 128 = 2**7, so this multiply rounds the same exact
        # quotient (subnormal, infinite and NaN included)
        mean = (tl.sum(s, axis=1) * 0.0078125)[:, None, None]
        dxal = tl.fma(-xhal, mean, wdal) * rstd
        dxah = tl.fma(-xhah, mean, wdah) * rstd
        dxbl = tl.fma(-xhbl, mean, wdbl) * rstd
        dxbh = tl.fma(-xhbh, mean, wdbh) * rstd
        tl.store(DX2 + offs, _pack(dxal, dxah), mask=m3)
        tl.store(DX2 + offs + P // 2, _pack(dxbl, dxbh), mask=m3)
        rows += NPROG * 8  # int64 rows; NPROG * 8 fits int32
    blk = b0 + tl.arange(0, K)
    poffs = blk.to(tl.int64)[:, None, None] * (2 * P) + wc
    pmask = (blk < NPROG)[:, None, None]
    tl.store(PART + poffs, _slot_sum(acc_al, K), mask=pmask)
    tl.store(PART + poffs + 1, _slot_sum(acc_ah, K), mask=pmask)
    tl.store(PART + poffs + P, _slot_sum(acc_bl, K), mask=pmask)
    tl.store(PART + poffs + P + 1, _slot_sum(acc_bh, K), mask=pmask)


# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own; no flushed subnormals.
_LAUNCH = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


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


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    T, H, _ = x_THV.shape
    token_minor = not x_THV.is_contiguous()
    gate_MV = gate_THV.contiguous().view(-1, V)
    weight_V = weight_V.contiguous()
    num_rows = gate_MV.shape[0]
    out_MV = torch.empty_like(gate_MV)
    rstd_M = torch.empty(num_rows, device=gate_MV.device, dtype=torch.float32)
    # Rows don't interact in the forward: any block of rows.
    block_rows, warps = 16, 4  # tuned for both layouts at 4k to 64k tokens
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
        num_warps=warps,
        **_LAUNCH,
    )
    return out_MV.view(x_THV.shape), rstd_M


def backward(grad_THV, x_THV, gate_THV, weight_V, rstd_M):
    """``x``'s, the gate's and the weight's gradients."""
    x_MV = x_THV.contiguous().view(-1, V)
    gate_MV = gate_THV.contiguous().view(-1, V)
    grad_MV = grad_THV.contiguous().view(-1, V)
    weight_V = weight_V.contiguous()
    num_rows = x_MV.shape[0]
    grad_x_MV = torch.empty_like(x_MV)
    grad_gate_MV = torch.empty_like(x_MV)
    sm_count = torch.cuda.get_device_properties(x_MV.device).multi_processor_count
    blocks = weight_grad_programs(num_rows, V, sm_count)
    partial = torch.empty(blocks, V, device=x_MV.device, dtype=torch.float32)
    # Two of native's blocks per program, 4 warps: 2 rows per thread, and
    # the 128 registers this takes leave 4 programs per SM.
    blocks_per_program = 2
    _backward_kernel[(triton.cdiv(blocks, blocks_per_program),)](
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
        K=blocks_per_program,
        num_warps=4,
        **_LAUNCH,
    )
    grad_weight_V = torch.empty(V, device=x_MV.device, dtype=torch.float32)
    cols, threads = reduce_rows_layout(blocks, V)
    reduce_rows_kernel[(V // cols,)](
        partial,
        grad_weight_V,
        blocks,
        V,
        COLS=cols,
        THREADS=threads,
        num_warps=threads // 32,
        **_LAUNCH,
    )
    return (
        grad_x_MV.view(x_THV.shape),
        grad_gate_MV.view(x_THV.shape),
        grad_weight_V.to(weight_V.dtype),
    )
