# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ATen's fp32 sigmoid and SiLU, ``div.rn(1, 1 + expf(-g))`` and
``div.rn(g, 1 + expf(-g))`` with libdevice's (non-FTZ) expf, at less cost and
bit for bit.

ptxas expands ``div.rn.f32 n, d`` into a fast path, ``r0 = MUFU.RCP(d)``,
``r1 = fma(r0, fma(-d, r0, 1), r0)``, ``q0 = fma(r1, n, 0)``,
``q = fma(r1, fma(-d, q0, n), q0)``, guarded by ``FCHK`` and a branch to a slow
subroutine for operands outside its range. These helpers issue expf and that
fast path themselves with packed (f32x2) arithmetic, and run the full path
only when an element of the call is outside a range in which the fast path is
exact, behind one branch per call:

- sigmoid: the fast path is exact for ``1 <= d < 2**126``; SiLU also needs
  ``2**-100 <= |g| < 2**126``.
- The bf16-pair helpers (``*_gate_bf16``) check ``|g| < 87`` instead, which
  also makes expf's ``.sat`` a no-op, so their fast path skips it; they unpack
  the bf16 gates and pack the bf16 outputs themselves.

Negated Newton steps (``rn = rcp(-d)``) give ``-q`` with every intermediate
the exact negation of ``div.rn``'s, so ``(-y) * (-q)`` costs no negation.

The PTX is generated at import from the step lists below. Packed f32x2
arithmetic (``fma/mul/add/sub .f32x2``, bitwise two scalar ops) needs sm_100
or newer.

Checked bit for bit on GB300 (sm_103): ``sigmoid_rn`` against libdevice's
expf and ``div.rn`` on all 2**32 fp32 ``g``, and every helper against
torch.sigmoid / F.silu on all bf16 gates.
"""

import triton
import triton.language as tl

_HEX = {
    "NC1": "BBBB989D",  # -log2(e) / 256
    "HALF": "3F000000",
    "C252": "437C0000",
    "MAGIC": "4B400001",
    "K127": "4B40007F",
    "NL2E": "BFB8AA3B",  # -log2(e), high part
    "NL2ELO": "B2A57060",  # -log2(e), low part
    "ONE": "3F800000",
    "NZERO": "80000000",
    "NEG1": "BF800000",
}


def _consts(names):
    return ["mov.b64 %s, {0f%s, 0f%s};" % (n, _HEX[n], _HEX[n]) for n in names]


def _expf_pair(sat_lo=None, sat_hi=None):
    """libdevice's expf(-g) for the pair in gx, into ee (t from .sat scalar fmas
    of sat_lo / sat_hi when given, else one packed fma without .sat)."""
    if sat_lo is None:
        s = ["fma.rn.f32x2 t, gx, NC1, HALF;"]
    else:
        s = [
            "fma.rn.sat.f32 ta, %s, 0fBBBB989D, 0f3F000000;" % sat_lo,
            "fma.rn.sat.f32 tb, %s, 0fBBBB989D, 0f3F000000;" % sat_hi,
            "mov.b64 t, {ta, tb};",
        ]
    return s + [
        "fma.rm.f32x2 j, t, C252, MAGIC;",
        "sub.rn.f32x2 nf, K127, j;",
        "fma.rn.f32x2 r, gx, NL2E, nf;",
        "fma.rn.f32x2 r, gx, NL2ELO, r;",
        "mov.b64 {ra, rb}, r;",
        "ex2.approx.ftz.f32 ea, ra;",
        "ex2.approx.ftz.f32 eb, rb;",
        "mov.b64 {ja, jb}, j;",
        "shl.b32 ja, ja, 23;",
        "shl.b32 jb, jb, 23;",
        "mov.b64 ee, {ea, eb};",
        "mov.b64 sc, {ja, jb};",
        "mul.rn.f32x2 ee, ee, sc;",
    ]


def _expf_scalar(g):
    """libdevice's expf(-g) for one fp32 g, into ef."""
    return [
        "fma.rn.sat.f32 ta, %s, 0fBBBB989D, 0f3F000000;" % g,
        "fma.rm.f32 jf, ta, 0f437C0000, 0f4B400001;",
        "sub.rn.f32 nff, 0f4B40007F, jf;",
        "fma.rn.f32 rf, %s, 0fBFB8AA3B, nff;" % g,
        "fma.rn.f32 rf, %s, 0fB2A57060, rf;" % g,
        "ex2.approx.ftz.f32 ef, rf;",
        "mov.b32 ji, jf;",
        "shl.b32 ji, ji, 23;",
        "mov.b32 scf, ji;",
        "mul.rn.f32 ef, ef, scf;",
    ]


def _neg_div_pair(silu, out):
    """-div.rn(n, d) for d = 1 + ee in d, n = 1 or gx, by negated Newton steps."""
    s = [
        "add.rn.f32x2 d, ee, ONE;",
        "mov.b64 {da, db}, d;",
        "neg.f32 da, da;",
        "neg.f32 db, db;",
        "rcp.approx.ftz.f32 ra, da;",
        "rcp.approx.ftz.f32 rb, db;",
        "mov.b64 rn, {ra, rb};",
        "fma.rn.f32x2 er, d, rn, ONE;",
        "fma.rn.f32x2 r1n, rn, er, rn;",
    ]
    if silu:
        return s + [
            "fma.rn.f32x2 q0n, r1n, gx, NZERO;",
            "fma.rn.f32x2 er, d, q0n, gx;",
            "fma.rn.f32x2 %s, r1n, er, q0n;" % out,
        ]
    return s + ["fma.rn.f32x2 er, d, r1n, ONE;", "fma.rn.f32x2 %s, r1n, er, r1n;" % out]


def _unpack_gate(g):
    return ["shl.b32 gi, %s, 16;" % g, "mov.b32 ga, gi;", "and.b32 gi, %s, 0xFFFF0000;" % g, "mov.b32 gb, gi;"]


def _asm(lines):
    return "{\n" + "\n".join(lines) + "\n}"


def _sigmoid_rn_ptx():
    # $0..$3 = div.rn(1, 1 + expf(-g)) for g = $4..$7
    s = [
        ".reg .pred p;",
        ".reg .b64 gx, t, j, nf, r, ee, sc, d0, d1, r0, nd, er, r1, q;",
        ".reg .b64 NEG1, C252, MAGIC, K127, NL2E, NL2ELO, ONE;",
        ".reg .f32 ra, rb, ea, eb, da, db, m, ta, tb;",
        ".reg .b32 ja, jb;",
    ]
    s += _consts(["NEG1", "C252", "MAGIC", "K127", "NL2E", "NL2ELO", "ONE"])
    for i in range(2):
        a, b = "$%d" % (4 + 2 * i), "$%d" % (5 + 2 * i)
        s += ["mov.b64 gx, {%s, %s};" % (a, b)] + _expf_pair(a, b)
        s += [
            "add.rn.f32x2 d%d, ee, ONE;" % i,
            "mov.b64 {da, db}, d%d;" % i,
            "rcp.approx.ftz.f32 ra, da;",
            "rcp.approx.ftz.f32 rb, db;",
            "mov.b64 r0, {ra, rb};",
            "mul.rn.f32x2 nd, d%d, NEG1;" % i,
            "fma.rn.f32x2 er, nd, r0, ONE;",
            "fma.rn.f32x2 r1, r0, er, r0;",
            "fma.rn.f32x2 er, nd, r1, ONE;",
            "fma.rn.f32x2 q, r1, er, r1;",
            "mov.b64 {$%d, $%d}, q;" % (2 * i, 2 * i + 1),
        ]
    s += ["mov.b64 {da, db}, d0;", "max.f32 m, da, db;", "mov.b64 {da, db}, d1;"]
    s += ["max.f32 m, m, da;", "max.f32 m, m, db;", "setp.ge.f32 p, m, 0f7E800000;"]
    s += ["@!p bra DONE_${:uid};"]
    for i in range(2):
        s += ["mov.b64 {da, db}, d%d;" % i]
        s += ["div.rn.f32 $%d, 0f3F800000, da;" % (2 * i), "div.rn.f32 $%d, 0f3F800000, db;" % (2 * i + 1)]
    return _asm(s + ["DONE_${:uid}:"])


_P = 4  # bf16 pairs of each row half per call


def _gate_bf16_ptx(silu):
    # outputs $0..$7: bf16 pairs of halves 0 and 1; inputs per half: -y low,
    # -y high (P each, fp32), gate pairs (P, b32)
    def op(h, k, p):
        return "$%d" % (2 * _P + 3 * _P * h + k * _P + p)

    qn = ["qn%d" % k for k in range(2 * _P)]
    s = [
        ".reg .pred p;",
        ".reg .b64 gx, t, j, nf, r, ee, sc, d, rn, er, r1n, q0n, ny, o, %s;" % ", ".join(qn),
        ".reg .b64 NC1, HALF, C252, MAGIC, K127, NL2E, NL2ELO, ONE, NZERO;",
        ".reg .f32 ra, rb, ea, eb, da, db, ga, gb, aa, ab, m, mn, ta, jf, nff, rf, ef, scf, df, qa, qb, ol, oh;",
        ".reg .b32 ja, jb, ji, gi;",
    ]
    s += _consts(["NC1", "HALF", "C252", "MAGIC", "K127", "NL2E", "NL2ELO", "ONE", "NZERO"])
    for h in range(2):
        for p in range(_P):
            first = h == 0 and p == 0
            s += _unpack_gate(op(h, 2, p)) + ["abs.f32 aa, ga;", "abs.f32 ab, gb;"]
            if first:
                s += ["max.NaN.f32 m, aa, ab;"] + (["min.f32 mn, aa, ab;"] if silu else [])
            else:
                s += ["max.NaN.f32 m, m, aa;", "max.NaN.f32 m, m, ab;"]
                s += ["min.f32 mn, mn, aa;", "min.f32 mn, mn, ab;"] if silu else []
            s += ["mov.b64 gx, {ga, gb};"] + _expf_pair() + _neg_div_pair(silu, qn[h * _P + p])
    # all |g| < 87 (NaN fails): no .sat needed and d < 2**126; SiLU's fast
    # path also needs |g| >= 2**-100
    s += ["setp.lt.f32 p, m, 0f42AE0000;"]
    s += ["setp.ge.and.f32 p, mn, 0f0D800000, p;"] if silu else []
    s += ["@p bra DONE_${:uid};"]
    for h in range(2):
        for p in range(_P):
            g = op(h, 2, p)
            for unpack, q in (("shl.b32 gi, %s, 16;" % g, "qa"), ("and.b32 gi, %s, 0xFFFF0000;" % g, "qb")):
                s += [unpack, "mov.b32 ga, gi;"] + _expf_scalar("ga")
                s += ["add.rn.f32 df, ef, 0f3F800000;"]
                if silu:
                    s += ["neg.f32 ga, ga;", "div.rn.f32 %s, ga, df;" % q]
                else:
                    s += ["div.rn.f32 %s, 0fBF800000, df;" % q]
            s += ["mov.b64 %s, {qa, qb};" % qn[h * _P + p]]
    s += ["DONE_${:uid}:"]
    for h in range(2):
        for p in range(_P):
            s += [
                "mov.b64 ny, {%s, %s};" % (op(h, 0, p), op(h, 1, p)),
                "mul.rn.f32x2 o, ny, %s;" % qn[h * _P + p],
                "mov.b64 {ol, oh}, o;",
                "cvt.rn.bf16x2.f32 $%d, oh, ol;" % (h * _P + p),
            ]
    return _asm(s)


_SIGMOID_RN = tl.constexpr(_sigmoid_rn_ptx())
_SIGMOID_GATE = tl.constexpr(_gate_bf16_ptx(silu=False))
_SILU_GATE = tl.constexpr(_gate_bf16_ptx(silu=True))
# Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
_GATE_CONSTRAINTS = tl.constexpr(
    ",".join(["=&r"] * (2 * _P) + (["f"] * (2 * _P) + ["r"] * _P) * 2)
)


@triton.jit
def sigmoid_rn(g):
    """ATen's fp32 sigmoid, ``div.rn(1, 1 + expf(-g))``, four elements at a time
    with packed (f32x2) arithmetic: libdevice's expf (non-FTZ), then the
    fast path, and ``div.rn`` for all four if any d is at or past 2**126 (or
    NaN), behind one branch."""
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    return tl.inline_asm_elementwise(
        _SIGMOID_RN,
        "=&f,=&f,=&f,=&f,f,f,f,f",
        [g],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def sigmoid_gate_bf16(nyl0, nyh0, g0, nyl1, nyh1, g1):
    """bf16(y * sigmoid(g)) on bf16 pairs of two row halves: ``g0``, ``g1`` are
    int32 holding two bf16 gates (low = even column), ``nyl*``, ``nyh*`` the
    fp32 ``-y`` of their low and high elements; returns the int32 pairs of
    bf16 outputs. Four pairs of each half per call: the fast path for all,
    without libdevice's ``.sat`` (a no-op for |g| < 87, where also
    d < 2**126), then expf with ``.sat`` and ``div.rn`` for all if any |g| is
    87 or more (or NaN), behind one branch."""
    return tl.inline_asm_elementwise(
        _SIGMOID_GATE,
        _GATE_CONSTRAINTS,
        [nyl0, nyh0, g0, nyl1, nyh1, g1],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def silu_gate_bf16(nyl0, nyh0, g0, nyl1, nyh1, g1):
    """``sigmoid_gate_bf16`` for ATen's SiLU, ``div.rn(g, 1 + expf(-g))``: the
    full path also when any |g| < 2**-100."""
    return tl.inline_asm_elementwise(
        _SILU_GATE,
        _GATE_CONSTRAINTS,
        [nyl0, nyh0, g0, nyl1, nyh1, g1],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=4,
    )
