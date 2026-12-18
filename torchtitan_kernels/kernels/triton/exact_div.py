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
