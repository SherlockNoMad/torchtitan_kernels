# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``microbatch_load_balance_local_stats`` that match its
native reference bit for bit on the validated environment below.

Native (eager) runs ATen's CUDA kernels one at a time: the scores' L1 norm
per token (``linalg_vector_norm``, a reduction over the last dim),
``clamp_min(1e-12)``, the division, the padding mask's product, the sum over
tokens, and the routing map's cast to fp32 and its sum over tokens. In
backward, the division's and the mask product's gradients, the norm's
gradient (``sgn(x) * grad``) after ``clamp_min``'s, and the sum over the
experts of the division's gradient with respect to the norm. These kernels
do the forward in one pass over the tokens plus a small final sum, and the
backward in one pass, with every rounding native makes:

- Each token's sum over its E experts (the norm in forward, the norm's
  gradient in backward) adds in the order of ATen's reduction over the last
  dim of a contiguous ``[T, E]`` (``Reduce.cuh``): from E = 128 the row is
  read in 4-element vectors, else one element at a time; ``lanes`` threads
  take vectors (elements) ``x``, ``x + lanes``, ...; element i of a vector
  goes to the lane's accumulator i (without vectors, the lane's k-th element
  to accumulator ``k % 4``), each from +0; the lane adds them as
  ``((a0 + a1) + a2) + a3``, and the lanes combine by halving tree
  (``w[x] += w[x + offset]`` for offset = lanes / 2, ..., 1). ``lanes``
  follows from E and T (``row_order``): 32 at every model's E from 16 tokens,
  64 below. ``kernels/triton/row_sum_order.py`` models E >= 128 from 16
  tokens; these kernels add E = 64 and fewer tokens.
- Both sums over tokens add in the order of ATen's sum over dim 0 of a
  contiguous ``[T, E]`` fp32, from ``kernels/triton/column_sum_order.py``.
  The counts sum 0s and 1s, which no order changes below 2^24 tokens, but
  they take the same order.
- Divisions are IEEE ``div.rn.f32``, subnormals kept (libdevice's
  ``div_rn`` is ``div.rn.ftz`` under Triton, which flushes them). Each
  divides by a token's clamped norm, so the kernels run div.rn's own fast
  path with its reciprocal step once per token, and ``div.rn`` itself where
  an operand leaves the range in which that path is exact (the comment above
  ``_FAST_D_MIN``). ``clamp_min`` keeps NaN; the mask multiplies by 1.0 or
  0.0, as the bool tensor's promotion does. A zero numerator takes the slow
  path, so padding columns read 1.0 (masked out of every result), and the
  backward divides ``g`` before the mask's product: ``(g / d) * keep`` is
  native's ``(g * keep) / d`` bit for bit, signed zeros, NaN and inf
  included.
- Every sum starts from +0, as ATen's accumulators do, so a -0 term never
  reaches a sum's result (the backward adds each term to +0 first, then pairs
  them as ATen does).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The orders are those of ATen's reduction kernels on
CUDA; other torch builds or GPUs (the SM count sets the sums over tokens'
split) can change them.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine_partials,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, tree

EXPERTS = (64, 160, 256)  # every model's E (MODEL_DIMS)
EPS = 1e-12  # normalize's eps, which native's clamp_min takes as fp32
_MAX_THREADS = 512  # ATen's reduction block size limit
_FINAL_UNROLL = 16
_LAUNCH = dict(enable_fp_fusion=False)


# Every division here divides by a token's clamped norm d, so div.rn's fast
# path splits: its reciprocal step once per token (_rcp_fast), its quotient
# step per element (q0 = r1 n, q = fma(r1, fma(-d, q0, n), q0)), with div.rn
# itself, four elements at a time behind one branch, where the operands leave
# a range in which the fast path is exact: d in [2**-25, 2**25] and |n| in
# [2**-75, 2**100) (5e9 random and edge pairs checked against div.rn on
# GB300), or n = +0 (-0 / d would come out +0). A sum of non-negative terms
# is at least each term, so every |x| <= d: |x / d| is at most 1, and only
# small or zero numerators need a check.
_FAST_D_MIN = tl.constexpr(2.0**-25)
_FAST_D_MAX = tl.constexpr(2.0**25)
_FAST_N_MIN = tl.constexpr(2.0**-75)
_FAST_X_MIN = tl.constexpr(2.0**-50)  # |x| from here: |x / d| >= 2**-75
_FAST_G_MAX = tl.constexpr(2.0**100)


@triton.jit
def _rcp_fast(d):
    """div.rn.f32's fast-path reciprocal of ``d``: ``r0 = MUFU.RCP(d)``,
    ``r1 = fma(r0, fma(-d, r0, 1), r0)``, as ptxas expands ``div.rn``."""
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 r0, t, nd;
        rcp.approx.ftz.f32 r0, $1;
        neg.f32 nd, $1;
        fma.rn.f32 t, nd, r0, 0f3F800000;
        fma.rn.f32 $0, r0, t, r0;
        }""",
        "=f,f",
        [d],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


def _quotient_asm(chain: int, check: str) -> str:
    # Four elements: n / d (chain 1) or (n / d) / d (chain 2) into $0..$3,
    # div.rn's fast path unless `check` (each element's setp line, from n,
    # d, r1 and the element's operand t at $(4 + k), $(8 + k), $(12 + k),
    # $(16 + k)) leaves one of r0..r3 false.
    fast, test, slow = [], [], []
    for k in range(4):
        n, d, r1, t = (f"${4 + 4 * j + k}" for j in range(4))
        fast.append(f"neg.f32 nd, {d};")
        src = n
        for i in range(chain):
            dst = f"${k}" if i == chain - 1 else "q1"
            fast += [
                f"mul.rn.f32 q0, {r1}, {src};",
                f"fma.rn.f32 e, nd, q0, {src};",
                f"fma.rn.f32 {dst}, {r1}, e, q0;",
            ]
            slow.append(f"div.rn.f32 {dst}, {src}, {d};")
            src = dst
        test += [line.format(k=k, n=n, t=t) for line in check.splitlines()]
    test += ["and.pred r0, r0, r1;", "and.pred r2, r2, r3;", "and.pred p, r0, r2;"]
    body = "\n".join(fast + test + ["@p bra DONE_${:uid};"] + slow + ["DONE_${:uid}:"])
    return (
        "{\n.reg .pred p, r0, r1, r2, r3;\n.reg .f32 nd, q0, e, q1, a;\n" + body + "\n}"
    )


_X_CHECK = "abs.f32 a, {n};\nsetp.ge.f32 r{k}, a, {t};"
_X_QUOTIENT_ASM = tl.constexpr(_quotient_asm(1, _X_CHECK))
_XX_QUOTIENT_ASM = tl.constexpr(_quotient_asm(2, _X_CHECK))


@triton.jit
def _x_quotient(x, d, r1, lo, TWICE: tl.constexpr):
    """``div.rn(x, d)`` (``div.rn(div.rn(x, d), d)`` with ``TWICE``) bit for
    bit, for d the clamped norm of x's token, ``r1 = _rcp_fast(d)`` and
    ``lo = _x_lo(d, 2**-75)`` (``2**-50`` with ``TWICE``): the fast path
    unless an ``|x| >= lo`` fails."""
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    return tl.inline_asm_elementwise(
        _XX_QUOTIENT_ASM if TWICE else _X_QUOTIENT_ASM,
        "=&f,=&f,=&f,=&f," + ",".join(["f"] * 16),
        [x, d, r1, lo],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _x_lo(d, LO: tl.constexpr):
    # _x_quotient's lo: LO where d is in range, else NaN, which no |x|
    # reaches (NaN d too).
    return tl.where((d >= _FAST_D_MIN) & (d <= _FAST_D_MAX), LO, float("nan"))


def _grad_asm(masked: bool) -> str:
    # Four elements: g / d (times keep if masked) + sgn(x) * gn into $0..$3,
    # from g, x, d, r1, lo, gn, z (= 0 * gn), keep at $(4 + 4 j + k). Fast
    # path (g / d's, and gn with x's sign) unless an |x| >= lo fails.
    names = ["g", "x", "d", "r1", "lo", "gn", "z"] + (["keep"] if masked else [])
    fast, test, slow = [], [], []
    for k in range(4):
        v = {n: f"${4 + 4 * j + k}" for j, n in enumerate(names)}
        scale = [f"mul.rn.f32 q1, q1, {v['keep']};"] if masked else []
        signed = [
            f"and.b32 s, {v['x']}, 0x80000000;",
            f"xor.b32 s, s, {v['gn']};",
        ]
        fast += [
            f"neg.f32 nd, {v['d']};",
            f"mul.rn.f32 q0, {v['r1']}, {v['g']};",
            f"fma.rn.f32 e, nd, q0, {v['g']};",
            f"fma.rn.f32 q1, {v['r1']}, e, q0;",
            *scale,
            *signed,
            f"add.rn.f32 ${k}, q1, s;",
        ]
        test += [f"abs.f32 a, {v['x']};", f"setp.ge.f32 r{k}, a, {v['lo']};"]
        slow += [
            f"div.rn.f32 q1, {v['g']}, {v['d']};",
            *scale,
            *signed,
            f"abs.f32 a, {v['x']};",
            "setp.gt.f32 r0, a, 0f00000000;",
            f"selp.b32 s, s, {v['z']}, r0;",
            f"add.rn.f32 ${k}, q1, s;",
        ]
    test += ["and.pred r0, r0, r1;", "and.pred r2, r2, r3;", "and.pred p, r0, r2;"]
    body = "\n".join(fast + test + ["@p bra DONE_${:uid};"] + slow + ["DONE_${:uid}:"])
    return (
        "{\n.reg .pred p, r0, r1, r2, r3;\n.reg .f32 nd, q0, e, q1, a, s;\n"
        + body
        + "\n}"
    )


_GRAD_ASM = tl.constexpr(_grad_asm(False))
_GRAD_MASKED_ASM = tl.constexpr(_grad_asm(True))


@triton.jit
def _grad(g, x, d, r1, lo, gn, keep, HAS_MASK: tl.constexpr):
    """``div.rn(g, d) * keep + sgn(x) * gn`` bit for bit (no ``keep``
    without ``HAS_MASK``), for ``r1 = _rcp_fast(d)`` and ``lo`` 2**-50 where
    d is in [2**-25, 2**25] and every g is +0 or has ``|g|`` in [2**-75,
    2**100), else NaN: g / d's fast path, and gn with x's sign (x nonzero),
    unless an ``|x| >= lo`` fails; else div.rn, and ``0 * gn`` for x zero or
    NaN. ``sgn(x) * gn`` takes gn's NaN as it is: the sum makes it NaN."""
    z = gn * 0.0
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    if HAS_MASK:
        return tl.inline_asm_elementwise(
            _GRAD_MASKED_ASM,
            "=&f,=&f,=&f,=&f," + ",".join(["f"] * 32),
            [g, x, d, r1, lo, gn, z, keep],
            dtype=tl.float32,
            is_pure=True,
            pack=4,
        )
    else:
        return tl.inline_asm_elementwise(
            _GRAD_ASM,
            "=&f,=&f,=&f,=&f," + ",".join(["f"] * 28),
            [g, x, d, r1, lo, gn, z],
            dtype=tl.float32,
            is_pure=True,
            pack=4,
        )


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_order(num_experts: int, num_rows: int) -> tuple[int, int]:
    """``(vec, lanes)`` of ATen's fp32 sum over the last dim of a contiguous
    ``[num_rows, num_experts]`` (``setReduceConfig``): elements per vector
    load, and the threads that split a row. ``row_sum_order.config`` (32
    lanes of 4-value vectors at E >= 128 from 16 rows) plus the cases it
    leaves to native: E = 64, read one element at a time, and fewer than 16
    rows, where E = 256 takes 64 lanes."""
    vec = 4 if num_experts >= 128 else 1
    dim0 = num_experts // vec
    d0p = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1p = _last_pow2(num_rows) if num_rows < _MAX_THREADS else _MAX_THREADS
    lanes = min(d0p, 32)
    height = min(d1p, _MAX_THREADS // lanes)
    lanes = min(d0p, _MAX_THREADS // height)
    # Each lane then holds at most 2 vectors (elements), which _row_sum
    # covers; the warps never split a row at these widths.
    assert -(-dim0 // lanes) <= 2
    return vec, lanes


def covers(scores_TE, routing_map_TE, padding_mask_T) -> bool:
    """Whether these kernels take the inputs: contiguous fp32 scores ``[T,
    E]`` with T >= 1 and E one of the models' (64, 160, 256), starting 16
    bytes into their storage times k (native's vector loads shift at other
    offsets; storages start aligned), a contiguous bool routing map of the
    same shape, and a contiguous bool padding mask ``[T]`` or None."""
    return (
        scores_TE.dtype == torch.float32
        and scores_TE.dim() == 2
        and scores_TE.shape[0] >= 1
        and scores_TE.shape[1] in EXPERTS
        and scores_TE.is_contiguous()
        and scores_TE.storage_offset() % 4 == 0
        and routing_map_TE.dtype == torch.bool
        and routing_map_TE.shape == scores_TE.shape
        and routing_map_TE.is_contiguous()
        and (
            padding_mask_T is None
            or (
                padding_mask_T.dtype == torch.bool
                and tuple(padding_mask_T.shape) == (scores_TE.shape[0],)
                and padding_mask_T.is_contiguous()
            )
        )
    )


@triton.jit
def _row_sum(
    t,
    R: tl.constexpr,
    BM: tl.constexpr,
    C: tl.constexpr,
    VEC: tl.constexpr,
    W: tl.constexpr,
):
    """``[R, BM, C]`` -> ``[BM]``: each row's sum in ATen's order over the
    last dim (module docstring), for terms already added to +0. Row b's
    column ``r * C + c`` (zero-padded from E) is ``t[r, b, c]``: with vectors,
    R is the vectors per lane and C = 4 W (the layout keeps a lane's vectors
    in its registers), else R = 1."""
    if VEC == 4:
        # Vector r * W + x, element i is t[r, :, 4 x + i], into lane x's
        # accumulator i.
        if R == 2:
            acc = tl.sum(t, axis=0)
        else:
            acc = tl.reshape(t, [BM, C])
        lane = lane_chain(acc, BM, W, 4)
    else:
        # Element k * W + x is lane x's k-th, into accumulator k (k < 2).
        t2 = tl.reshape(t, [BM, C])
        if C == 2 * W:
            lane = tl.sum(tl.reshape(t2, [BM, 2, W]), axis=1)
        else:
            lane = t2
    # w[x] += w[x + o] for o = W / 2, .., 1 (ATen's block_x_reduce; W <= 64):
    # at 64 lanes the warps combine first (lane_tree adds within each warp
    # first, ATen's order where warps split a row, not lanes).
    return tree(lane, BM, W)


@triton.jit
def _clamp(norm, eps):
    # clamp_min(norm, eps), which passes NaN through
    return tl.where(norm != norm, norm, tl.maximum(norm, eps))


@triton.jit
def _split4(acc, R: tl.constexpr, BH: tl.constexpr, C: tl.constexpr):
    # [R, 4 * BH, C] (step i, warp y at row i * BH + y) -> four [BH, R * C]
    u = tl.permute(tl.reshape(acc, [R, 4, BH, C]), (2, 0, 3, 1))
    even, odd = tl.split(tl.reshape(u, [BH, R * C, 2, 2]))
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    return a0, a1, a2, a3


@triton.jit
def _forward_kernel(
    X,
    RMAP,
    MASK,
    NORM,
    PART,
    num_rows,
    stride,
    part_strides,
    eps,
    E: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    BH: tl.constexpr,
    VEC: tl.constexpr,
    W: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """CTA z of the sums over tokens (``column_sum_order``): its rows
    ``y + BH * z + (4 j + i) * stride``, 4 * BH per step, each token's norm
    (stored) and normalized scores, accumulated with the routing map's 0s
    and 1s; then each sum's CTA result. Grid ``(ctas,)``."""
    z = tl.program_id(0)
    col = tl.arange(0, R)[:, None, None] * C + tl.arange(0, C)[None, None, :]
    cmask = col < E
    i4 = tl.arange(0, 4)
    y = tl.arange(0, BH)
    first = tl.reshape(i4[:, None] * stride + (y[None, :] + BH * z), [4 * BH])
    acc_p = tl.zeros([R, 4 * BH, C], tl.float32)
    acc_c = tl.zeros([R, 4 * BH, C], tl.float32)
    for j in range(0, tl.cdiv(num_rows - BH * z, 4 * stride)):
        rows = first + j * 4 * stride
        rmask = rows < num_rows
        offs = rows.to(tl.int64)[None, :, None] * E + col
        m3 = rmask[None, :, None] & cmask
        # Padding reads 1, not 0: a zero numerator takes the division's slow
        # path.
        x = tl.load(X + offs, mask=m3, other=1.0)
        r = tl.load(RMAP + offs, mask=m3, other=0).to(tl.float32)
        if HAS_MASK:
            pad = tl.load(MASK + rows, mask=rmask, other=1)
        if E == R * C:
            # Rows past the end (x = 1) leave their norms unstored.
            norm = _row_sum(tl.abs(x), R, 4 * BH, C, VEC, W)
        else:
            norm = _row_sum(tl.where(m3, tl.abs(x), 0.0), R, 4 * BH, C, VEC, W)
        tl.store(NORM + rows, norm, mask=rmask)
        d = _clamp(norm, eps)
        p = _x_quotient(
            x,
            d[None, :, None],
            _rcp_fast(d)[None, :, None],
            _x_lo(d, _FAST_N_MIN)[None, :, None],
            False,
        )
        if E == R * C:
            # The mask's product, and 0 * p (a finite p's ±0, which adds as
            # +0 does) past the end.
            keep = rmask
            if HAS_MASK:
                keep = keep & (pad == 0)
            acc_p += p * tl.where(keep, 1.0, 0.0)[None, :, None]
        else:
            if HAS_MASK:
                p = p * tl.where(pad != 0, 0.0, 1.0)[None, :, None]
            acc_p += tl.where(m3, p, 0.0)
        acc_c += r
    cols = tl.arange(0, R * C)
    cmask2 = cols < E
    c0, c1, c2, c3 = _split4(acc_c, R, BH, C)
    store_partials(PART, c0, c1, c2, c3, z, cols, cmask2, part_strides, BH, R * C)
    p0, p1, p2, p3 = _split4(acc_p, R, BH, C)
    store_partials(
        PART + part_strides[0],
        p0,
        p1,
        p2,
        p3,
        z,
        cols,
        cmask2,
        part_strides,
        BH,
        R * C,
    )


@triton.jit
def _final_kernel(
    PART,
    COUNTS,
    PROB_SUMS,
    ctas,
    part_strides,
    E: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    """``combine_partials`` of the counts (``program_id(1)`` 0) or the score
    sums (1) into their output, added onto it with ``ACCUMULATE``. Grid
    ``(cdiv(E, CB), 2)``."""
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < E
    which = tl.program_id(1)
    s = combine_partials(
        PART + which * part_strides[0],
        ctas,
        cols,
        cmask,
        part_strides,
        BH,
        CB,
        UNROLL,
    )
    for k in tl.static_range(2):
        out = COUNTS if k == 0 else PROB_SUMS
        m = cmask & (which == k)
        if ACCUMULATE:
            s_k = tl.load(out + cols, mask=m, other=0.0) + s
        else:
            s_k = s
        tl.store(out + cols, s_k, mask=m)


@triton.jit
def _g_all_fast(g):
    # Whether every g takes the fast path over a d in range: +0, or |g| in
    # [2**-75, 2**100).
    ag = tl.abs(g)
    fast = (g.to(tl.int32, bitcast=True) == 0) | (
        (ag >= _FAST_N_MIN) & (ag < _FAST_G_MAX)
    )
    return tl.min(fast.to(tl.int32)) != 0


@triton.jit
def _load_rows(
    X, NORM, MASK, rows, num_rows, col, E: tl.constexpr, HAS_MASK: tl.constexpr
):
    # A block's scores, norms and padding flags; rows past the end read the
    # last row (their results are not stored).
    r = tl.minimum(rows, num_rows - 1)
    x = tl.load(X + (r.to(tl.int64)[None, :, None] * E + col))
    norm = tl.load(NORM + r)
    if HAS_MASK:
        pad = tl.load(MASK + r)
    else:
        pad = r
    return x, norm, pad


@triton.jit
def _backward_kernel(
    X,
    MASK,
    NORM,
    G,
    GRAD_X,
    num_rows,
    eps,
    E: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    BM: tl.constexpr,
    VEC: tl.constexpr,
    W: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """Score gradients, ``BM`` tokens at a time: the division's ``gp / d``
    plus the norm's ``sgn(x) * gn``, with ``gn`` the token's sum of ``-gp *
    ((x / d) / d)`` where its norm passed ``clamp_min``. E fills the tile (64,
    256). A persistent grid: program i takes blocks i, i + programs, ..., each
    block's loads issued before the previous block's math."""
    tl.static_assert(E == R * C)
    ar = tl.arange(0, BM)
    col = tl.arange(0, R)[:, None, None] * C + tl.arange(0, C)[None, None, :]
    # g at the tile's shape (one load per program): a [R, 1, C] load takes a
    # layout of its own, which the products would then follow.
    g = tl.load(G + (col + 0 * ar[None, :, None]))
    all_g_fast = _g_all_fast(g)
    rows = tl.program_id(0) * BM + ar
    x, norm, pad = _load_rows(X, NORM, MASK, rows, num_rows, col, E, HAS_MASK)
    for _ in range(tl.program_id(0), tl.cdiv(num_rows, BM), tl.num_programs(0)):
        rows_next = rows + tl.num_programs(0) * BM
        x_next, norm_next, pad_next = _load_rows(
            X, NORM, MASK, rows_next, num_rows, col, E, HAS_MASK
        )
        offs = tl.minimum(rows, num_rows - 1).to(tl.int64)[None, :, None] * E + col
        dr = _clamp(norm, eps)
        d = dr[None, :, None]
        r1 = _rcp_fast(dr)[None, :, None]
        q = _x_quotient(x, d, r1, _x_lo(dr, _FAST_X_MIN)[None, :, None], True)
        if HAS_MASK:
            # Native's gp = g * mask, then gp / d. With mask 0 (a padding
            # token) that is ±0 / d = (g / d) * 0, with the same sign and
            # NaN; dividing g keeps zeros off the slow path.
            keep = tl.where(pad != 0, 0.0, 1.0)[None, :, None]
            gp = g * keep
        else:
            keep = d  # unused
            gp = g
        gn = tl.where(norm >= eps, _row_sum((-gp * q) + 0.0, R, BM, C, VEC, W), 0.0)
        lo = tl.where(all_g_fast, _x_lo(dr, _FAST_X_MIN), float("nan"))[None, :, None]
        out = _grad(g, x, d, r1, lo, gn[None, :, None], keep, HAS_MASK)
        tl.store(GRAD_X + offs, out, mask=(rows < num_rows)[None, :, None])
        rows, x, norm, pad = rows_next, x_next, norm_next, pad_next


@triton.jit
def _row_sum_160(tm, tt, BM: tl.constexpr):
    """``[4, BM, 32]`` terms (row b's column ``32 k + c`` at ``[k, b, c]``)
    and ``[BM, 32]`` (column ``128 + c``), each added to +0 -> ``[BM]``, in
    ATen's order at E = 160: 40 vectors of 4 over 32 lanes, so vector ``8 k
    + c // 4`` (column ``32 k + c``) is lane ``8 k + c // 4``'s first, and
    lanes 0..7 take a second (columns 128..159). With 8 threads per row,
    thread ``c // 4`` holds lanes ``c // 4 + 8 k``: the chains and the tree's
    first two steps (lane + 16, + 8) are its own, the last three (+ 4, 2, 1)
    cross threads."""
    u = tl.reshape(tl.permute(tm, (1, 2, 0)), [BM, 32, 2, 2])
    even, odd = tl.split(u)  # chunk k = 2 h + l: l = 0 (k = 0, 2), 1 (1, 3)
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    w0 = lane_chain(a0 + tt, BM, 8, 4)
    w1 = lane_chain(a1, BM, 8, 4)
    w2 = lane_chain(a2, BM, 8, 4)
    w3 = lane_chain(a3, BM, 8, 4)
    return tree((w0 + w2) + (w1 + w3), BM, 8)


@triton.jit
def _load_rows_160(X, NORM, MASK, rows, num_rows, colm, colt, HAS_MASK: tl.constexpr):
    r = tl.minimum(rows, num_rows - 1)
    r64 = r.to(tl.int64)
    xm = tl.load(X + (r64[None, :, None] * 160 + colm))
    xt = tl.load(X + (r64[:, None] * 160 + colt))
    norm = tl.load(NORM + r)
    if HAS_MASK:
        pad = tl.load(MASK + r)
    else:
        pad = r
    return xm, xt, norm, pad


@triton.jit
def _backward_kernel_160(
    X,
    MASK,
    NORM,
    G,
    GRAD_X,
    num_rows,
    eps,
    BM: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """``_backward_kernel`` at E = 160 without its padding to 256: each row
    as four ``[32]`` chunks (columns 0..127) and a fifth (128..159), 8
    threads per row (``_row_sum_160``)."""
    ar = tl.arange(0, BM)
    c32 = tl.arange(0, 32)
    colm = tl.arange(0, 4)[:, None, None] * 32 + c32[None, None, :]
    colt = 128 + c32[None, :]
    gm = tl.load(G + (colm + 0 * ar[None, :, None]))
    gt = tl.load(G + (colt + 0 * ar[:, None]))
    all_g_fast = _g_all_fast(gm) & _g_all_fast(gt)
    rows = tl.program_id(0) * BM + ar
    xm, xt, norm, pad = _load_rows_160(
        X, NORM, MASK, rows, num_rows, colm, colt, HAS_MASK
    )
    for _ in range(tl.program_id(0), tl.cdiv(num_rows, BM), tl.num_programs(0)):
        rows_next = rows + tl.num_programs(0) * BM
        xm_next, xt_next, norm_next, pad_next = _load_rows_160(
            X, NORM, MASK, rows_next, num_rows, colm, colt, HAS_MASK
        )
        r64 = tl.minimum(rows, num_rows - 1).to(tl.int64)
        dr = _clamp(norm, eps)
        r1 = _rcp_fast(dr)
        lox = _x_lo(dr, _FAST_X_MIN)
        qm = _x_quotient(
            xm, dr[None, :, None], r1[None, :, None], lox[None, :, None], True
        )
        qt = _x_quotient(xt, dr[:, None], r1[:, None], lox[:, None], True)
        if HAS_MASK:
            # As in _backward_kernel.
            keep = tl.where(pad != 0, 0.0, 1.0)
            gpm = gm * keep[None, :, None]
            gpt = gt * keep[:, None]
        else:
            keep = dr  # unused
            gpm = gm
            gpt = gt
        gn = tl.where(
            norm >= eps, _row_sum_160((-gpm * qm) + 0.0, (-gpt * qt) + 0.0, BM), 0.0
        )
        lo = tl.where(all_g_fast, lox, float("nan"))
        outm = _grad(
            gm,
            xm,
            dr[None, :, None],
            r1[None, :, None],
            lo[None, :, None],
            gn[None, :, None],
            keep[None, :, None],
            HAS_MASK,
        )
        outt = _grad(
            gt,
            xt,
            dr[:, None],
            r1[:, None],
            lo[:, None],
            gn[:, None],
            keep[:, None],
            HAS_MASK,
        )
        live = rows < num_rows
        tl.store(
            GRAD_X + (r64[None, :, None] * 160 + colm), outm, mask=live[None, :, None]
        )
        tl.store(GRAD_X + (r64[:, None] * 160 + colt), outt, mask=live[:, None])
        rows, xm, xt, norm, pad = rows_next, xm_next, xt_next, norm_next, pad_next


def _tile(num_experts: int, num_rows: int) -> tuple[int, int, int, int]:
    """``(vec, lanes, R, C)``: ATen's row order (``row_order``) and the
    ``[R, rows, C]`` tile ``_row_sum`` takes for E padded to a power of 2."""
    vec, lanes = row_order(num_experts, num_rows)
    ep = triton.next_power_of_2(num_experts)
    r = ep // (vec * lanes) if vec == 4 else 1
    return vec, lanes, r, ep // r


def forward(scores_TE, routing_map_TE, padding_mask_T):
    """``counts_E``, ``prob_sums_E`` and each token's L1 norm ``norm_T``
    (fp32, for the backward)."""
    num_rows, num_experts = scores_TE.shape
    device = scores_TE.device
    counts_E = torch.empty(num_experts, device=device, dtype=torch.float32)
    prob_sums_E = torch.empty_like(counts_E)
    norm_T = torch.empty(num_rows, device=device, dtype=torch.float32)
    has_mask = padding_mask_T is not None
    vec, lanes, r, c = _tile(num_experts, num_rows)
    # A [T, E] whose byte offsets pass 32 bits sums over tokens in row
    # pieces (ATen's 32-bit indexing), each piece's sum added in order.
    for k, (start, n) in enumerate(row_pieces(num_rows, num_experts, element_size=4)):
        height, ctas, stride = column_sum_config(n, num_experts, device)
        part = partials(2, num_experts, height, ctas, device)
        _forward_kernel[(ctas,)](
            scores_TE[start : start + n],
            routing_map_TE[start : start + n],
            padding_mask_T[start : start + n] if has_mask else scores_TE,
            norm_T[start : start + n],
            part,
            n,
            stride,
            part.stride(),
            EPS,
            E=num_experts,
            R=r,
            C=c,
            BH=height,
            VEC=vec,
            W=lanes,
            HAS_MASK=has_mask,
            num_warps=4,
            **_LAUNCH,
        )
        # 16 threads per program: latency-bound chains, spread over more SMs.
        cb = min(r * c, max(1, 16 // height), 128)
        _final_kernel[(triton.cdiv(num_experts, cb), 2)](
            part,
            counts_E,
            prob_sums_E,
            ctas,
            part.stride(),
            E=num_experts,
            BH=height,
            CB=cb,
            UNROLL=_FINAL_UNROLL,
            ACCUMULATE=k > 0,
            num_warps=max(1, min(16, height * cb // 32)),
            **_LAUNCH,
        )
    return counts_E, prob_sums_E, norm_T


# (token rows per block, warps, programs per SM) of the backward, by E.
_BWD_CONFIG: dict[int, tuple[int, int, int]] = {
    64: (16, 4, 8),
    160: (8, 2, 8),
    256: (4, 4, 8),
}


def backward(grad_prob_sums_E, scores_TE, padding_mask_T, norm_T):
    """The scores' gradient."""
    num_rows, num_experts = scores_TE.shape
    grad_TE = torch.empty_like(scores_TE)
    vec, lanes, r, c = _tile(num_experts, num_rows)
    has_mask = padding_mask_T is not None
    block_rows, num_warps, per_sm = _BWD_CONFIG[num_experts]
    sms = torch.cuda.get_device_properties(scores_TE.device).multi_processor_count
    programs = min(triton.cdiv(num_rows, block_rows), sms * per_sm)
    if num_experts == 160:
        _backward_kernel_160[(programs,)](
            scores_TE,
            padding_mask_T if has_mask else scores_TE,
            norm_T,
            grad_prob_sums_E.contiguous(),
            grad_TE,
            num_rows,
            EPS,
            BM=block_rows,
            HAS_MASK=has_mask,
            num_warps=num_warps,
            **_LAUNCH,
        )
        return grad_TE
    _backward_kernel[(programs,)](
        scores_TE,
        padding_mask_T if has_mask else scores_TE,
        norm_T,
        grad_prob_sums_E.contiguous(),
        grad_TE,
        num_rows,
        EPS,
        E=num_experts,
        R=r,
        C=c,
        BM=block_rows,
        VEC=vec,
        W=lanes,
        HAS_MASK=has_mask,
        num_warps=num_warps,
        **_LAUNCH,
    )
    return grad_TE
