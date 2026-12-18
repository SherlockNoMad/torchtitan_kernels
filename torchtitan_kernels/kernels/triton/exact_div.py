# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""IEEE division (``div.rn.f32``) for ATen's sigmoid and SiLU, at less cost.

ptxas expands ``div.rn.f32 n, d`` into a fast path, ``r0 = MUFU.RCP(d)``,
``r1 = fma(r0, fma(-d, r0, 1), r0)``, ``q0 = fma(r1, n, 0)``,
``q = fma(r1, fma(-d, q0, n), q0)``, guarded by ``FCHK`` and a branch to a slow
subroutine for operands outside its range. These helpers issue that fast path
themselves and the full ``div.rn`` only where the operands are outside a
range in which the fast path is exact, which skips the check and its branch
bookkeeping on every element:

- ``rcp_rn(d)`` = ``div.rn(1, d)`` for ``d >= 1`` or NaN (ATen's sigmoid,
  ``d = 1 + expf(-g)``); ``div.rn`` runs for ``d >= 2**126`` (a subnormal or
  zero quotient).
- ``div_rn(n, d)`` = ``div.rn(n, d)`` for ``d >= 1`` or NaN (ATen's SiLU, ``n =
  g``); ``div.rn`` runs for ``d >= 2**126`` and for ``|n| < 2**-100`` or
  ``|n| >= 2**126``.

Both equal ``div.rn`` bit for bit for every fp32 ``g`` with
``d = 1 + expf(-g)`` (all 2**32 values checked on GB300, sm_103).
"""

import triton
import triton.language as tl


@triton.jit
def rcp_rn(d):
    """``div.rn.f32(1, d)`` for ``d >= 1`` (or NaN), four elements at a time:
    the fast path for all four, then ``div.rn`` for all four if any is at or
    past 2**126 (or NaN), behind one branch."""
    return tl.inline_asm_elementwise(
        """{
        .reg .pred p;
        .reg .f32 r0, e, r1, nd, m;
        rcp.approx.ftz.f32 r0, $4;
        neg.f32 nd, $4;
        fma.rn.f32 e, nd, r0, 0f3F800000;
        fma.rn.f32 r1, r0, e, r0;
        fma.rn.f32 e, nd, r1, 0f3F800000;
        fma.rn.f32 $0, r1, e, r1;
        rcp.approx.ftz.f32 r0, $5;
        neg.f32 nd, $5;
        fma.rn.f32 e, nd, r0, 0f3F800000;
        fma.rn.f32 r1, r0, e, r0;
        fma.rn.f32 e, nd, r1, 0f3F800000;
        fma.rn.f32 $1, r1, e, r1;
        rcp.approx.ftz.f32 r0, $6;
        neg.f32 nd, $6;
        fma.rn.f32 e, nd, r0, 0f3F800000;
        fma.rn.f32 r1, r0, e, r0;
        fma.rn.f32 e, nd, r1, 0f3F800000;
        fma.rn.f32 $2, r1, e, r1;
        rcp.approx.ftz.f32 r0, $7;
        neg.f32 nd, $7;
        fma.rn.f32 e, nd, r0, 0f3F800000;
        fma.rn.f32 r1, r0, e, r0;
        fma.rn.f32 e, nd, r1, 0f3F800000;
        fma.rn.f32 $3, r1, e, r1;
        max.f32 m, $4, $5;
        max.f32 m, m, $6;
        max.f32 m, m, $7;
        setp.lt.f32 p, m, 0f7E800000;
        @p bra RCP_DONE_${:uid};
        div.rn.f32 $0, 0f3F800000, $4;
        div.rn.f32 $1, 0f3F800000, $5;
        div.rn.f32 $2, 0f3F800000, $6;
        div.rn.f32 $3, 0f3F800000, $7;
        RCP_DONE_${:uid}:
        }""",
        "=f,=f,=f,=f,f,f,f,f",
        [d],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def div_rn(n, d):
    """``div.rn.f32(n, d)`` for ``d >= 1`` (or NaN)."""
    return tl.inline_asm_elementwise(
        """{
        .reg .pred p;
        .reg .f32 r0, e, r1, nd, q0, an;
        rcp.approx.ftz.f32 r0, $2;
        neg.f32 nd, $2;
        fma.rn.f32 e, nd, r0, 0f3F800000;
        fma.rn.f32 r1, r0, e, r0;
        fma.rn.f32 q0, r1, $1, 0f00000000;
        fma.rn.f32 e, nd, q0, $1;
        fma.rn.f32 $0, r1, e, q0;
        abs.f32 an, $1;
        setp.ge.f32 p, $2, 0f7E800000;
        setp.lt.or.f32 p, an, 0f0D800000, p;
        setp.ge.or.f32 p, an, 0f7E800000, p;
        @p div.rn.f32 $0, $1, $2;
        }""",
        "=f,f,f",
        [n, d],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def sigmoid_rn(g):
    """ATen's fp32 sigmoid, ``div.rn(1, 1 + expf(-g))``, four elements at a time
    with packed (f32x2) arithmetic: libdevice's expf (non-FTZ), then
    ``rcp_rn``'s fast path, ``div.rn`` behind one branch."""
    return tl.inline_asm_elementwise(
        """
        {
                .reg .pred p;
                .reg .b64 gx, x, t, j, nf, r, e, sc, d0, d1, r0, nd, er, r1, q, q0, g0, g1;
                .reg .b64 NEG1, C252, MAGIC, K127, NL2E, NL2ELO, ONE, ZERO;
                .reg .f32 ra, rb, ea, eb, da, db, m, ga, lo, hi, ta, tb;
                .reg .b32 ja, jb;
                mov.b64 NEG1, {0fBF800000, 0fBF800000};
                mov.b64 C252, {0f437C0000, 0f437C0000};
                mov.b64 MAGIC, {0f4B400001, 0f4B400001};
                mov.b64 K127, {0f4B40007F, 0f4B40007F};
                mov.b64 NL2E, {0fBFB8AA3B, 0fBFB8AA3B};
                mov.b64 NL2ELO, {0fB2A57060, 0fB2A57060};
                mov.b64 ONE, {0f3F800000, 0f3F800000};
                mov.b64 ZERO, {0f00000000, 0f00000000};
                mov.b64 gx, {$4, $5};
                fma.rn.sat.f32 ta, $4, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $5, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d0, e, ONE;
                mov.b64 {da, db}, d0;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 r0, {ra, rb};
                mul.rn.f32x2 nd, d0, NEG1;
                fma.rn.f32x2 er, nd, r0, ONE;
                fma.rn.f32x2 r1, r0, er, r0;
                fma.rn.f32x2 er, nd, r1, ONE;
                fma.rn.f32x2 q, r1, er, r1;
                mov.b64 {$0, $1}, q;
                mov.b64 gx, {$6, $7};
                fma.rn.sat.f32 ta, $6, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $7, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d1, e, ONE;
                mov.b64 {da, db}, d1;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 r0, {ra, rb};
                mul.rn.f32x2 nd, d1, NEG1;
                fma.rn.f32x2 er, nd, r0, ONE;
                fma.rn.f32x2 r1, r0, er, r0;
                fma.rn.f32x2 er, nd, r1, ONE;
                fma.rn.f32x2 q, r1, er, r1;
                mov.b64 {$2, $3}, q;
                mov.b64 {da, db}, d0;
                max.f32 m, da, db;
                mov.b64 {da, db}, d1;
                max.f32 m, m, da;
                max.f32 m, m, db;
                setp.ge.f32 p, m, 0f7E800000;
                @!p bra DONE_${:uid};
                mov.b64 {da, db}, d0;
                div.rn.f32 $0, 0f3F800000, da;
                div.rn.f32 $1, 0f3F800000, db;
                mov.b64 {da, db}, d1;
                div.rn.f32 $2, 0f3F800000, da;
                div.rn.f32 $3, 0f3F800000, db;
                DONE_${:uid}:
                }
        """,
        "=f,=f,=f,=f,f,f,f,f",
        [g],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def silu_rn(g):
    """ATen's fp32 SiLU, ``div.rn(g, 1 + expf(-g))``, four elements at a time
    with packed (f32x2) arithmetic, as ``sigmoid_rn``."""
    return tl.inline_asm_elementwise(
        """
        {
                .reg .pred p;
                .reg .b64 gx, x, t, j, nf, r, e, sc, d0, d1, r0, nd, er, r1, q, q0, g0, g1;
                .reg .b64 NEG1, C252, MAGIC, K127, NL2E, NL2ELO, ONE, ZERO;
                .reg .f32 ra, rb, ea, eb, da, db, m, ga, lo, hi, ta, tb;
                .reg .b32 ja, jb;
                mov.b64 NEG1, {0fBF800000, 0fBF800000};
                mov.b64 C252, {0f437C0000, 0f437C0000};
                mov.b64 MAGIC, {0f4B400001, 0f4B400001};
                mov.b64 K127, {0f4B40007F, 0f4B40007F};
                mov.b64 NL2E, {0fBFB8AA3B, 0fBFB8AA3B};
                mov.b64 NL2ELO, {0fB2A57060, 0fB2A57060};
                mov.b64 ONE, {0f3F800000, 0f3F800000};
                mov.b64 ZERO, {0f00000000, 0f00000000};
                mov.b64 gx, {$4, $5};
                fma.rn.sat.f32 ta, $4, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $5, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d0, e, ONE;
                mov.b64 {da, db}, d0;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 r0, {ra, rb};
                mul.rn.f32x2 nd, d0, NEG1;
                fma.rn.f32x2 er, nd, r0, ONE;
                fma.rn.f32x2 r1, r0, er, r0;
                fma.rn.f32x2 q0, r1, gx, ZERO;
                fma.rn.f32x2 er, nd, q0, gx;
                fma.rn.f32x2 q, r1, er, q0;
                mov.b64 g0, gx;
                mov.b64 {$0, $1}, q;
                mov.b64 gx, {$6, $7};
                fma.rn.sat.f32 ta, $6, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $7, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d1, e, ONE;
                mov.b64 {da, db}, d1;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 r0, {ra, rb};
                mul.rn.f32x2 nd, d1, NEG1;
                fma.rn.f32x2 er, nd, r0, ONE;
                fma.rn.f32x2 r1, r0, er, r0;
                fma.rn.f32x2 q0, r1, gx, ZERO;
                fma.rn.f32x2 er, nd, q0, gx;
                fma.rn.f32x2 q, r1, er, q0;
                mov.b64 g1, gx;
                mov.b64 {$2, $3}, q;
                mov.b64 {da, db}, d0;
                max.f32 m, da, db;
                mov.b64 {da, db}, d1;
                max.f32 m, m, da;
                max.f32 m, m, db;
                abs.f32 ga, $4;
                min.f32 lo, ga, 0f7F800000;
                max.f32 hi, ga, 0f00000000;
                abs.f32 ga, $5;
                min.f32 lo, lo, ga;
                max.f32 hi, hi, ga;
                abs.f32 ga, $6;
                min.f32 lo, lo, ga;
                max.f32 hi, hi, ga;
                abs.f32 ga, $7;
                min.f32 lo, lo, ga;
                max.f32 hi, hi, ga;
                max.f32 m, m, hi;
                setp.lt.f32 p, lo, 0f0D800000;
                setp.ge.or.f32 p, m, 0f7E800000, p;
                @!p bra DONE_${:uid};
                mov.b64 {da, db}, d0;
                div.rn.f32 $0, $4, da;
                div.rn.f32 $1, $5, db;
                mov.b64 {da, db}, d1;
                div.rn.f32 $2, $6, da;
                div.rn.f32 $3, $7, db;
                DONE_${:uid}:
                }
        """,
        "=f,=f,=f,=f,f,f,f,f",
        [g],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def sigmoid_gate4(x, r, nw, g):
    """``(x * r) * w * sigmoid(g)``, each multiply rounded on its own, from
    ``nw = -w``; ATen's sigmoid as ``sigmoid_rn``."""
    return tl.inline_asm_elementwise(
        """
        {
                .reg .pred p;
                .reg .b64 gx, t, j, nf, r, e, sc, d0, d1, rn, er, r1n, q0n, qn0, qn1, ny0, ny1, xx, rr, ww, o;
                .reg .b64 C252, MAGIC, K127, NL2E, NL2ELO, ONE, NZERO;
                .reg .f32 ra, rb, ea, eb, da, db, m, ga, lo, hi, ta, tb, qa, qb, nga, ngb;
                .reg .b32 ja, jb;
                mov.b64 C252, {0f437C0000, 0f437C0000};
                mov.b64 MAGIC, {0f4B400001, 0f4B400001};
                mov.b64 K127, {0f4B40007F, 0f4B40007F};
                mov.b64 NL2E, {0fBFB8AA3B, 0fBFB8AA3B};
                mov.b64 NL2ELO, {0fB2A57060, 0fB2A57060};
                mov.b64 ONE, {0f3F800000, 0f3F800000};
                mov.b64 NZERO, {0f80000000, 0f80000000};
                mov.b64 xx, {$4, $5};
                mov.b64 rr, {$8, $9};
                mov.b64 ww, {$12, $13};
                mul.rn.f32x2 ny0, xx, rr;
                mul.rn.f32x2 ny0, ny0, ww;
                mov.b64 gx, {$16, $17};
                fma.rn.sat.f32 ta, $16, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $17, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d0, e, ONE;
                mov.b64 {da, db}, d0;
                neg.f32 da, da;
                neg.f32 db, db;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 rn, {ra, rb};
                fma.rn.f32x2 er, d0, rn, ONE;
                fma.rn.f32x2 r1n, rn, er, rn;
                fma.rn.f32x2 er, d0, r1n, ONE;
                fma.rn.f32x2 qn0, r1n, er, r1n;
                mov.b64 xx, {$6, $7};
                mov.b64 rr, {$10, $11};
                mov.b64 ww, {$14, $15};
                mul.rn.f32x2 ny1, xx, rr;
                mul.rn.f32x2 ny1, ny1, ww;
                mov.b64 gx, {$18, $19};
                fma.rn.sat.f32 ta, $18, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $19, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d1, e, ONE;
                mov.b64 {da, db}, d1;
                neg.f32 da, da;
                neg.f32 db, db;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 rn, {ra, rb};
                fma.rn.f32x2 er, d1, rn, ONE;
                fma.rn.f32x2 r1n, rn, er, rn;
                fma.rn.f32x2 er, d1, r1n, ONE;
                fma.rn.f32x2 qn1, r1n, er, r1n;
                mov.b64 {da, db}, d0;
                max.f32 m, da, db;
                mov.b64 {da, db}, d1;
                max.f32 m, m, da;
                max.f32 m, m, db;
                setp.ge.f32 p, m, 0f7E800000;
                @!p bra DONE_${:uid};
                mov.b64 {da, db}, d0;
                div.rn.f32 qa, 0fBF800000, da;
                div.rn.f32 qb, 0fBF800000, db;
                mov.b64 qn0, {qa, qb};
                mov.b64 {da, db}, d1;
                div.rn.f32 qa, 0fBF800000, da;
                div.rn.f32 qb, 0fBF800000, db;
                mov.b64 qn1, {qa, qb};
                DONE_${:uid}:
                mul.rn.f32x2 o, ny0, qn0;
                mov.b64 {$0, $1}, o;
                mul.rn.f32x2 o, ny1, qn1;
                mov.b64 {$2, $3}, o;
                }
        """,
        "=f,=f,=f,=f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f",
        [x, r, nw, g],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def silu_gate4(x, r, nw, g):
    """``(x * r) * w * silu(g)``, each multiply rounded on its own, from
    ``nw = -w``; ATen's SiLU as ``silu_rn``."""
    return tl.inline_asm_elementwise(
        """
        {
                .reg .pred p;
                .reg .b64 gx, t, j, nf, r, e, sc, d0, d1, rn, er, r1n, q0n, qn0, qn1, ny0, ny1, xx, rr, ww, o;
                .reg .b64 C252, MAGIC, K127, NL2E, NL2ELO, ONE, NZERO;
                .reg .f32 ra, rb, ea, eb, da, db, m, ga, lo, hi, ta, tb, qa, qb, nga, ngb;
                .reg .b32 ja, jb;
                mov.b64 C252, {0f437C0000, 0f437C0000};
                mov.b64 MAGIC, {0f4B400001, 0f4B400001};
                mov.b64 K127, {0f4B40007F, 0f4B40007F};
                mov.b64 NL2E, {0fBFB8AA3B, 0fBFB8AA3B};
                mov.b64 NL2ELO, {0fB2A57060, 0fB2A57060};
                mov.b64 ONE, {0f3F800000, 0f3F800000};
                mov.b64 NZERO, {0f80000000, 0f80000000};
                mov.b64 xx, {$4, $5};
                mov.b64 rr, {$8, $9};
                mov.b64 ww, {$12, $13};
                mul.rn.f32x2 ny0, xx, rr;
                mul.rn.f32x2 ny0, ny0, ww;
                mov.b64 gx, {$16, $17};
                fma.rn.sat.f32 ta, $16, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $17, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d0, e, ONE;
                mov.b64 {da, db}, d0;
                neg.f32 da, da;
                neg.f32 db, db;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 rn, {ra, rb};
                fma.rn.f32x2 er, d0, rn, ONE;
                fma.rn.f32x2 r1n, rn, er, rn;
                fma.rn.f32x2 q0n, r1n, gx, NZERO;
                fma.rn.f32x2 er, d0, q0n, gx;
                fma.rn.f32x2 qn0, r1n, er, q0n;
                mov.b64 xx, {$6, $7};
                mov.b64 rr, {$10, $11};
                mov.b64 ww, {$14, $15};
                mul.rn.f32x2 ny1, xx, rr;
                mul.rn.f32x2 ny1, ny1, ww;
                mov.b64 gx, {$18, $19};
                fma.rn.sat.f32 ta, $18, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $19, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d1, e, ONE;
                mov.b64 {da, db}, d1;
                neg.f32 da, da;
                neg.f32 db, db;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 rn, {ra, rb};
                fma.rn.f32x2 er, d1, rn, ONE;
                fma.rn.f32x2 r1n, rn, er, rn;
                fma.rn.f32x2 q0n, r1n, gx, NZERO;
                fma.rn.f32x2 er, d1, q0n, gx;
                fma.rn.f32x2 qn1, r1n, er, q0n;
                mov.b64 {da, db}, d0;
                max.f32 m, da, db;
                mov.b64 {da, db}, d1;
                max.f32 m, m, da;
                max.f32 m, m, db;
                abs.f32 ga, $16;
                min.f32 lo, ga, 0f7F800000;
                max.f32 hi, ga, 0f00000000;
                abs.f32 ga, $17;
                min.f32 lo, lo, ga;
                max.f32 hi, hi, ga;
                abs.f32 ga, $18;
                min.f32 lo, lo, ga;
                max.f32 hi, hi, ga;
                abs.f32 ga, $19;
                min.f32 lo, lo, ga;
                max.f32 hi, hi, ga;
                max.f32 m, m, hi;
                setp.lt.f32 p, lo, 0f0D800000;
                setp.ge.or.f32 p, m, 0f7E800000, p;
                @!p bra DONE_${:uid};
                mov.b64 {da, db}, d0;
                neg.f32 nga, $16;
                div.rn.f32 qa, nga, da;
                neg.f32 ngb, $17;
                div.rn.f32 qb, ngb, db;
                mov.b64 qn0, {qa, qb};
                mov.b64 {da, db}, d1;
                neg.f32 nga, $18;
                div.rn.f32 qa, nga, da;
                neg.f32 ngb, $19;
                div.rn.f32 qb, ngb, db;
                mov.b64 qn1, {qa, qb};
                DONE_${:uid}:
                mul.rn.f32x2 o, ny0, qn0;
                mov.b64 {$0, $1}, o;
                mul.rn.f32x2 o, ny1, qn1;
                mov.b64 {$2, $3}, o;
                }
        """,
        "=f,=f,=f,=f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f",
        [x, r, nw, g],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def sigmoid_mul4(ny, g):
    """``y * sigmoid(g)`` from ``ny = -y``; ATen's sigmoid as ``sigmoid_rn``."""
    return tl.inline_asm_elementwise(
        """
        {
                .reg .pred p;
                .reg .b64 gx, t, j, nf, r, e, sc, d0, d1, rn, er, r1n, q0n, qn0, qn1, ny0, ny1, xx, rr, ww, o;
                .reg .b64 C252, MAGIC, K127, NL2E, NL2ELO, ONE, NZERO;
                .reg .f32 ra, rb, ea, eb, da, db, m, ga, lo, hi, ta, tb, qa, qb, nga, ngb;
                .reg .b32 ja, jb;
                mov.b64 C252, {0f437C0000, 0f437C0000};
                mov.b64 MAGIC, {0f4B400001, 0f4B400001};
                mov.b64 K127, {0f4B40007F, 0f4B40007F};
                mov.b64 NL2E, {0fBFB8AA3B, 0fBFB8AA3B};
                mov.b64 NL2ELO, {0fB2A57060, 0fB2A57060};
                mov.b64 ONE, {0f3F800000, 0f3F800000};
                mov.b64 NZERO, {0f80000000, 0f80000000};
                mov.b64 ny0, {$4, $5};
                mov.b64 gx, {$8, $9};
                fma.rn.sat.f32 ta, $8, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $9, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d0, e, ONE;
                mov.b64 {da, db}, d0;
                neg.f32 da, da;
                neg.f32 db, db;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 rn, {ra, rb};
                fma.rn.f32x2 er, d0, rn, ONE;
                fma.rn.f32x2 r1n, rn, er, rn;
                fma.rn.f32x2 er, d0, r1n, ONE;
                fma.rn.f32x2 qn0, r1n, er, r1n;
                mov.b64 ny1, {$6, $7};
                mov.b64 gx, {$10, $11};
                fma.rn.sat.f32 ta, $10, 0fBBBB989D, 0f3F000000;
                fma.rn.sat.f32 tb, $11, 0fBBBB989D, 0f3F000000;
                mov.b64 t, {ta, tb};
                fma.rm.f32x2 j, t, C252, MAGIC;
                sub.rn.f32x2 nf, K127, j;
                fma.rn.f32x2 r, gx, NL2E, nf;
                fma.rn.f32x2 r, gx, NL2ELO, r;
                mov.b64 {ra, rb}, r;
                ex2.approx.ftz.f32 ea, ra;
                ex2.approx.ftz.f32 eb, rb;
                mov.b64 {ja, jb}, j;
                shl.b32 ja, ja, 23;
                shl.b32 jb, jb, 23;
                mov.b64 e, {ea, eb};
                mov.b64 sc, {ja, jb};
                mul.rn.f32x2 e, e, sc;
                add.rn.f32x2 d1, e, ONE;
                mov.b64 {da, db}, d1;
                neg.f32 da, da;
                neg.f32 db, db;
                rcp.approx.ftz.f32 ra, da;
                rcp.approx.ftz.f32 rb, db;
                mov.b64 rn, {ra, rb};
                fma.rn.f32x2 er, d1, rn, ONE;
                fma.rn.f32x2 r1n, rn, er, rn;
                fma.rn.f32x2 er, d1, r1n, ONE;
                fma.rn.f32x2 qn1, r1n, er, r1n;
                mov.b64 {da, db}, d0;
                max.f32 m, da, db;
                mov.b64 {da, db}, d1;
                max.f32 m, m, da;
                max.f32 m, m, db;
                setp.ge.f32 p, m, 0f7E800000;
                @!p bra DONE_${:uid};
                mov.b64 {da, db}, d0;
                div.rn.f32 qa, 0fBF800000, da;
                div.rn.f32 qb, 0fBF800000, db;
                mov.b64 qn0, {qa, qb};
                mov.b64 {da, db}, d1;
                div.rn.f32 qa, 0fBF800000, da;
                div.rn.f32 qb, 0fBF800000, db;
                mov.b64 qn1, {qa, qb};
                DONE_${:uid}:
                mul.rn.f32x2 o, ny0, qn0;
                mov.b64 {$0, $1}, o;
                mul.rn.f32x2 o, ny1, qn1;
                mov.b64 {$2, $3}, o;
                }
        """,
        "=f,=f,=f,=f,f,f,f,f,f,f,f,f",
        [ny, g],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )
