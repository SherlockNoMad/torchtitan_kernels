# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``situ_glu`` that match its native reference bit for
bit on the validated environment below.

Native (eager) computes in fp32 on the bf16 gate ``g`` and up ``u``, with
ATen's CUDA kernels (``beta = 4``, ``linear_beta = 25``; a division by a
Python scalar is a multiply by its fp32 reciprocal):

- ``t1 = tanhf(g * 0.25)``, ``b = t1 * 4``, ``s = sigmoid(g) = div.rn(1, 1 +
  expf(-g))``, ``c = b * s``;
- ``t2 = tanhf(u * fp32(1 / 25))``, ``e = t2 * 25`` (``e = u`` without
  ``linear_beta``);
- ``out = bf16(c * e)``.

``tanhf`` is CUDA's, libdevice's ``__nv_tanhf``: for ``|x| >= 0.6``, ``1 -
2 / (2^(2 log2(e) |x|) + 1)`` with ``ex2.approx`` and ``rcp.approx`` (and a
select of 1 from ``|x| >= 9.0109``), its sign copied from ``x``; below, an
odd polynomial of degree 9 by fmas. ``expf`` is libdevice's (non-FTZ).

Its backward (eager autograd), for the output gradient ``d`` (fp32 of bf16):
``gc = d * e``, ``ge = d * c``; ATen's tanh backward ``a * (1 - y * y)``,
which nvcc contracts to ``a * fma(-y, y, 1)``, and sigmoid backward ``(a *
(1 - y)) * y``:

- ``grad_u = bf16(((ge * 25) * fma(-t2, t2, 1)) * fp32(1 / 25))`` (``bf16(d
  * c)`` without ``linear_beta``);
- ``grad_g = bf16(((gc * b) * (1 - s)) * s + (((gc * s) * 4) * fma(-t1, t1,
  1)) * 0.25)``.

These kernels run the same IEEE operations on the same values, in the same
order, with no contraction and no flush to zero, two elements per
instruction: each thread loads bf16 pairs as int32 words, and one block of
inline PTX computes all its words with packed fp32 arithmetic
(``fma/mul/add.rn.f32x2``, bitwise two scalar operations) and the scalar
``ex2.approx``/``rcp.approx`` both tanhs and the sigmoid's ``expf`` need:

- ``tanhf``: libdevice's steps on pairs, both branches computed and one
  selected per element (as the scalar code does). The select of 1 from
  ``|x| >= 9.0109`` is left out: the exponential branch gives 1 there too
  (every fp32 ``x`` checked).
- ``sigmoid``: libdevice's ``expf`` steps and ``div.rn``'s fast path
  (``exact_div``), negated: ``qn = -s``, with every product that takes ``s``
  or ``b`` taking ``qn`` or ``-b = t1 * -4`` (exact negations, so the same
  bits, signed zeros included). If any gate of a thread's block is ``|g| >=
  87`` or NaN, the block takes the full path (``expf`` with ``.sat``,
  ``rcp.rn``), behind one branch per thread.
- The tanh backward's ``fma(-t, t, 1)`` takes ``-t`` from a packed multiply:
  ``fma(t, t, -1)`` is its negation except where it is 0 (``+0`` both ways),
  and the sign of that zero reaches the gradients.

A program takes ``rows x cols`` words of the ``[T, F / 2]`` word grid
(``cols`` the largest power of two up to 256 that divides ``F / 2``), on a
2D grid of row blocks and column blocks (past 65535 column blocks, the rest
in z): no index division; int64 offsets. Compiled without fp contraction (``enable_fp_fusion=False``) and
without flushing denormals (``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0. The packed f32x2 arithmetic needs sm_100 or newer
(and the bits of ``ex2.approx`` and ``rcp.approx`` are the GPU's).
"""

import functools
import struct

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

from torchtitan_kernels.kernels.triton.exact_div import (
    _asm,
    _expf_pair,
    _expf_scalar,
    _HEX,
)

# The scalars the kernels are compiled for: every flavor's (beta, linear_beta)
# and the unbounded up projection.
BETA = 4.0
LINEAR_BETA = 25.0

_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
_MAX_COLS = 256  # words of a row per program
_MAX_GRID_Y = 65535


def _f32(x: float) -> str:
    return "%08X" % struct.unpack("<I", struct.pack("<f", x))[0]


def _recip(x: float) -> float:
    # ATen's reciprocal of a Python scalar divisor: 1.0f / float(x), in fp32.
    one, divisor = torch.tensor([1.0, x], dtype=torch.float32)
    return (one / divisor).item()


_K = dict(_HEX)
_K.update(
    {
        "NEG2": "C0000000",
        "ZERO": "00000000",
        "K2L2E": "4038AA3B",  # 2 log2(e)
        "P4": "3C80F082",  # tanhf's polynomial, highest degree first
        "P3": "BD563CAE",
        "P2": "3E085941",
        "P1": "BEAAA9ED",
        "IBETA": _f32(_recip(BETA)),  # 0.25
        "NBETA": _f32(-BETA),
        "ILBETA": _f32(_recip(LINEAR_BETA)),  # fp32(1 / 25)
        "LBETA": _f32(LINEAR_BETA),
    }
)
# tanhf: |x| from which the exponential branch runs
_TANH_EXP = "0f3F19999A"


def _consts(names):
    return ["mov.b64 %s, {0f%s, 0f%s};" % (n, _K[n], _K[n]) for n in names]


_CONSTS = [
    "NC1",
    "HALF",
    "C252",
    "MAGIC",
    "K127",
    "NL2E",
    "NL2ELO",
    "ONE",
    "NEG1",
    "NEG2",
    "ZERO",
    "K2L2E",
    "P4",
    "P3",
    "P2",
    "P1",
    "IBETA",
    "NBETA",
    "ILBETA",
    "LBETA",
]

_REGS = [
    ".reg .pred p, pc;",
    ".reg .b64 gx, t, j, nf, r, ee, sc, d, rn, er, r1n, qn, m, q, x2, pp,"
    " ax, t1, nb, c, ux, dx, t2, e, f, dd, gc, ge, nt, k, gd, gu, gbn, gsn, om,"
    " gg1, gg2, gg;",
    ".reg .b64 %s;" % ", ".join(_CONSTS),
    ".reg .b32 ra, rb, ea, eb, da, db, ga, gb, ta, jf, nff, rf, ef, scf, df;",
    ".reg .b32 ja, jb, ji, gi, mm, mh, aa, xa, xb, qa, qb, pa, pb, sa, oa, ob;",
]


def _unpack(word, lo, hi):
    # A word's two bf16 as fp32: a bf16 is an fp32's high half.
    return [
        "shl.b32 %s, %s, 16;" % (lo, word),
        "and.b32 %s, %s, 0xFFFF0000;" % (hi, word),
    ]


def _tanh_half(x, q, pv, out):
    # One element of the pair: q's sign from x, then the branch |x| selects.
    # libdevice's select of q = 1 from |x| >= 9.0109 is left out: q is
    # already 1 there (checked on every fp32 x).
    return [
        "abs.f32 aa, %s;" % x,
        "and.b32 sa, %s, 0x80000000;" % x,
        "or.b32 %s, %s, sa;" % (q, q),
        "setp.ge.f32 pc, aa, %s;" % _TANH_EXP,
        "selp.b32 %s, %s, %s, pc;" % (out, q, pv),
    ]


def _tanh_pair(x, out):
    # out = libdevice's tanhf of the pair x, both branches on pairs.
    return (
        [
            # exponential branch: q = 1 - 2 / (2^(2 log2(e) |x|) + 1)
            "mul.rn.f32x2 m, %s, K2L2E;" % x,
            "mov.b64 {ea, eb}, m;",
            "abs.f32 ea, ea;",
            "abs.f32 eb, eb;",
            "ex2.approx.ftz.f32 ea, ea;",
            "ex2.approx.ftz.f32 eb, eb;",
            "mov.b64 m, {ea, eb};",
            "add.rn.f32x2 m, m, ONE;",
            "mov.b64 {ea, eb}, m;",
            "rcp.approx.ftz.f32 ea, ea;",
            "rcp.approx.ftz.f32 eb, eb;",
            "mov.b64 m, {ea, eb};",
            "fma.rn.f32x2 q, m, NEG2, ONE;",
            # polynomial branch
            "mul.rn.f32x2 x2, %s, %s;" % (x, x),
            "fma.rn.f32x2 pp, P4, x2, P3;",
            "fma.rn.f32x2 pp, pp, x2, P2;",
            "fma.rn.f32x2 pp, pp, x2, P1;",
            "fma.rn.f32x2 pp, pp, x2, ZERO;",
            "fma.rn.f32x2 pp, pp, %s, %s;" % (x, x),
            "mov.b64 {xa, xb}, %s;" % x,
            "mov.b64 {qa, qb}, q;",
            "mov.b64 {pa, pb}, pp;",
        ]
        + _tanh_half("xa", "qa", "pa", "oa")
        + _tanh_half("xb", "qb", "pb", "ob")
        + ["mov.b64 %s, {oa, ob};" % out]
    )


def _neg_sigmoid_fast():
    # qn = -sigmoid(gx): expf without .sat and div.rn's fast path, negated;
    # exact for |g| < 87.
    return _expf_pair() + [
        "add.rn.f32x2 d, ee, ONE;",
        "mov.b64 {da, db}, d;",
        "neg.f32 da, da;",
        "neg.f32 db, db;",
        "rcp.approx.ftz.f32 ra, da;",
        "rcp.approx.ftz.f32 rb, db;",
        "mov.b64 rn, {ra, rb};",
        "fma.rn.f32x2 er, d, rn, ONE;",
        "fma.rn.f32x2 r1n, rn, er, rn;",
        "fma.rn.f32x2 er, d, r1n, ONE;",
        "fma.rn.f32x2 qn, r1n, er, r1n;",
    ]


def _neg_sigmoid_full():
    # _neg_sigmoid_fast's qn for any gates: libdevice's expf (with .sat) and
    # rcp.rn, one element at a time.
    s = ["mov.b64 {ga, gb}, gx;"]
    for g, q in (("ga", "qa"), ("gb", "qb")):
        s += _expf_scalar(g)
        s += ["add.rn.f32 df, ef, 0f3F800000;", "rcp.rn.f32 %s, df;" % q]
        s += ["neg.f32 %s, %s;" % (q, q)]
    return s + ["mov.b64 qn, {qa, qb};"]


def _gate(word, full):
    # From a gate word: t1 = tanhf(g / beta), nb = -beta * t1, qn = -s and
    # c = beta * t1 * s.
    return (
        _unpack(word, "ga", "gb")
        + ["mov.b64 gx, {ga, gb};", "mul.rn.f32x2 ax, gx, IBETA;"]
        + _tanh_pair("ax", "t1")
        + ["mul.rn.f32x2 nb, t1, NBETA;"]
        + (_neg_sigmoid_full() if full else _neg_sigmoid_fast())
        + ["mul.rn.f32x2 c, nb, qn;"]
    )


def _up(word, bounded):
    # From an up word: ux, and (bounded) t2 = tanhf(u / linear_beta) and
    # e = linear_beta * t2 (else e = u).
    s = _unpack(word, "ga", "gb") + ["mov.b64 ux, {ga, gb};"]
    if not bounded:
        return s + ["mov.b64 e, ux;"]
    return s + [
        "mul.rn.f32x2 dx, ux, ILBETA;",
        *_tanh_pair("dx", "t2"),
        "mul.rn.f32x2 e, t2, LBETA;",
    ]


def _pack(x, word):
    # The bf16 pair of x into word.
    return ["mov.b64 {oa, ob}, %s;" % x, "cvt.rn.bf16x2.f32 %s, ob, oa;" % word]


def _slow_block(gates):
    # p: some gate of the block has |g| >= 87 (bf16 0x42AE) or is NaN.
    s = []
    for i, g in enumerate(gates):
        if i == 0:
            s += ["and.b32 mm, %s, 0x7FFF7FFF;" % g]
        else:
            s += ["and.b32 aa, %s, 0x7FFF7FFF;" % g, "max.u16x2 mm, mm, aa;"]
    return s + [
        "shr.b32 mh, mm, 16;",
        "and.b32 mm, mm, 0xFFFF;",
        "max.u32 mm, mm, mh;",
        "setp.ge.u32 p, mm, 0x42AE;",
    ]


def _blocks(n, gate, word):
    # The fast path for every word, or the full path for every word.
    s = list(_REGS) + _consts(_CONSTS) + _slow_block([gate(k) for k in range(n)])
    s += ["@p bra FULL_${:uid};"]
    for k in range(n):
        s += word(k, False)
    s += ["bra.uni DONE_${:uid};", "FULL_${:uid}:"]
    for k in range(n):
        s += word(k, True)
    return _asm(s + ["DONE_${:uid}:"])


def _forward_ptx(n, bounded):
    # $0..: output words; then n gate words, n up words.
    def word(k, full):
        return (
            _gate("$%d" % (n + k), full)
            + _up("$%d" % (2 * n + k), bounded)
            + ["mul.rn.f32x2 f, c, e;"]
            + _pack("f", "$%d" % k)
        )

    return _blocks(n, lambda k: "$%d" % (n + k), word)


def _backward_ptx(n, bounded):
    # $0..: gate gradient words, then up gradient words; then n words each of
    # the output gradient, the gate and up.
    def word(k, full):
        s = _gate("$%d" % (3 * n + k), full) + _up("$%d" % (4 * n + k), bounded)
        s += _unpack("$%d" % (2 * n + k), "ga", "gb") + ["mov.b64 dd, {ga, gb};"]
        s += ["mul.rn.f32x2 gc, dd, e;"]
        if bounded:
            s += [
                "mul.rn.f32x2 ge, dd, c;",
                "mul.rn.f32x2 ge, ge, LBETA;",
                # tanh backward: ((ge * linear_beta) * fma(-t2, t2, 1)) /
                # linear_beta
                "mul.rn.f32x2 nt, t2, NEG1;",
                "fma.rn.f32x2 k, nt, t2, ONE;",
                "mul.rn.f32x2 gd, ge, k;",
                "mul.rn.f32x2 gu, gd, ILBETA;",
            ]
        else:
            s += ["mul.rn.f32x2 gu, dd, c;"]
        s += [
            # -(gc * s), -(gc * b)
            "mul.rn.f32x2 gbn, gc, qn;",
            "mul.rn.f32x2 gsn, gc, nb;",
            # sigmoid backward: (gs * (1 - s)) * s
            "add.rn.f32x2 om, qn, ONE;",
            "mul.rn.f32x2 gg1, gsn, om;",
            "mul.rn.f32x2 gg1, gg1, qn;",
            # tanh backward: ((gb * beta) * fma(-t1, t1, 1)) / beta (fma(t,
            # t, -1) would negate it but for a zero)
            "mul.rn.f32x2 gbn, gbn, NBETA;",
            "mul.rn.f32x2 nt, t1, NEG1;",
            "fma.rn.f32x2 k, nt, t1, ONE;",
            "mul.rn.f32x2 gg2, gbn, k;",
            "mul.rn.f32x2 gg2, gg2, IBETA;",
            "add.rn.f32x2 gg, gg1, gg2;",
        ]
        return s + _pack("gg", "$%d" % k) + _pack("gu", "$%d" % (n + k))

    return _blocks(n, lambda k: "$%d" % (3 * n + k), word)


@functools.cache
def _ptx(backward: bool, words: int, bounded: bool) -> tuple[str, str]:
    """The inline PTX of a kernel's block of ``words`` words per thread and
    its constraints (outputs, then inputs, int32 words)."""
    if backward:
        return _backward_ptx(words, bounded), _constraints(2 * words, 3 * words)
    return _forward_ptx(words, bounded), _constraints(words, 2 * words)


def _constraints(outs, ins):
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    return ",".join(["=&r"] * outs + ["r"] * ins)


@triton.jit
def _tile(T, W, ROWS: tl.constexpr, COLS: tl.constexpr, COL_CHECK: tl.constexpr):
    # The program's rows x cols words: their row indices (int64) and columns,
    # and which exist. Grid: (row blocks, column blocks split over y and z
    # past 65535), so no index is divided.
    row_block = tl.program_id(0)
    col_block = tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)
    rows = row_block.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = col_block * COLS + tl.arange(0, COLS)
    mask = (rows < T)[:, None]
    if COL_CHECK:
        mask = mask & (col_block < W // COLS)
    return rows[:, None], cols[None, :], mask


@triton.jit(do_not_specialize=["T"])
def _forward_kernel(
    GATE_UP,
    HIDDEN,
    T,
    W,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    COL_CHECK: tl.constexpr,
    EVEN: tl.constexpr,
    WORDS: tl.constexpr,
    ASM: tl.constexpr,
    CONSTRAINTS: tl.constexpr,
):
    # As int32 words: GATE_UP [T, 2, W] (gate, then up), HIDDEN [T, W].
    rows, cols, mask = _tile(T, W, ROWS, COLS, COL_CHECK)
    gate = GATE_UP.to(tl.pointer_type(tl.int32)) + rows * (2 * W) + cols
    out = HIDDEN.to(tl.pointer_type(tl.int32)) + rows * W + cols
    if EVEN:
        g = tl.load(gate)
        u = tl.load(gate + W)
    else:
        g = tl.load(gate, mask=mask)
        u = tl.load(gate + W, mask=mask)
    o = tl.inline_asm_elementwise(
        ASM, CONSTRAINTS, [g, u], dtype=tl.int32, is_pure=True, pack=WORDS
    )
    if EVEN:
        tl.store(out, o)
    else:
        tl.store(out, o, mask=mask)


@triton.jit(do_not_specialize=["T"])
def _backward_kernel(
    GRAD_HIDDEN,
    GATE_UP,
    GRAD_GATE_UP,
    T,
    W,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    COL_CHECK: tl.constexpr,
    EVEN: tl.constexpr,
    WORDS: tl.constexpr,
    ASM: tl.constexpr,
    CONSTRAINTS: tl.constexpr,
):
    # As int32 words: GRAD_HIDDEN [T, W], GATE_UP and GRAD_GATE_UP [T, 2, W].
    rows, cols, mask = _tile(T, W, ROWS, COLS, COL_CHECK)
    grad = GRAD_HIDDEN.to(tl.pointer_type(tl.int32)) + rows * W + cols
    GU = GATE_UP.to(tl.pointer_type(tl.int32))
    GRAD_GU = GRAD_GATE_UP.to(tl.pointer_type(tl.int32))
    gate = rows * (2 * W) + cols
    if EVEN:
        d = tl.load(grad)
        g = tl.load(GU + gate)
        u = tl.load(GU + gate + W)
    else:
        d = tl.load(grad, mask=mask)
        g = tl.load(GU + gate, mask=mask)
        u = tl.load(GU + gate + W, mask=mask)
    grad_g, grad_u = tl.inline_asm_elementwise(
        ASM,
        CONSTRAINTS,
        [d, g, u],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=WORDS,
    )
    if EVEN:
        tl.store(GRAD_GU + gate, grad_g)
        tl.store(GRAD_GU + gate + W, grad_u)
    else:
        tl.store(GRAD_GU + gate, grad_g, mask=mask)
        tl.store(GRAD_GU + gate + W, grad_u, mask=mask)


def covers(
    gate_up_T2F: torch.Tensor, *, beta: float, linear_beta: float | None
) -> bool:
    """Whether these kernels take the call: a contiguous bf16 CUDA
    ``gate_up_T2F`` ``[T, 2, F]`` (any T and F), ``beta = 4.0`` and
    ``linear_beta`` 25.0 or None (Python floats)."""
    return (
        type(beta) is float
        and beta == BETA
        and (
            linear_beta is None
            or (type(linear_beta) is float and linear_beta == LINEAR_BETA)
        )
        and gate_up_T2F.dim() == 3
        and gate_up_T2F.shape[1] == 2
        and gate_up_T2F.dtype == torch.bfloat16
        and gate_up_T2F.is_cuda
        and gate_up_T2F.is_contiguous()
    )


def _aligned(x: torch.Tensor) -> torch.Tensor:
    # A contiguous bf16 tensor the kernels read as int32 words (pairs): copied
    # first if it starts off a 16-byte boundary.
    return x.clone() if x.data_ptr() % 16 else x


def _pad(x: torch.Tensor) -> torch.Tensor:
    # x with one more (zero) column: an odd F runs as F + 1 (no model's F is
    # odd).
    return torch.nn.functional.pad(x, (0, 1))


# Launch shapes by size, tuned on GB300 (they don't change the bits): (words
# per call up to which it runs, words per thread, warps per program). Small
# calls, latency bound, spread their words over more, smaller threads; large
# ones amortize each thread's setup over more words.
_FORWARD_SHAPES = ((2**17, 1, 4), (2**19, 2, 4), (2**23, 4, 2), (2**24, 8, 2))
_FORWARD_SHAPE = (16, 1)
_BACKWARD_SHAPES = ((2**17, 1, 4), (2**19, 2, 4), (2**22, 4, 2))
_BACKWARD_SHAPE = (8, 1)


def _shape(backward: bool, numel: int) -> tuple[int, int]:
    """(words per thread, warps per program) for a call of ``numel`` words."""
    for limit, words, warps in _BACKWARD_SHAPES if backward else _FORWARD_SHAPES:
        if numel <= limit:
            return words, warps
    return _BACKWARD_SHAPE if backward else _FORWARD_SHAPE


# Kernels compiled for 16-byte aligned tensors, by kernel, device, row
# length, tile and index width of the token count: everything else Triton
# specializes them on is fixed.
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}


def _launch(kernel, backward, tensors, num_tokens, num_words, bounded):
    """Launch ``kernel`` on ``tensors`` on the current stream.

    A ``JITFunction`` launch specializes its arguments on every call, about
    10 us more host time than the kernel takes on the GPU at RL decode sizes:
    the kernel compiled for these constants launches directly, as
    ``JITFunction.run`` does after its lookup.
    """
    words, warps = _shape(backward, num_tokens * num_words)
    # cols: the largest power of two up to _MAX_COLS (and a program's words)
    # that divides num_words
    cols = min(num_words & -num_words, _MAX_COLS, 32 * warps * words)
    rows = 32 * warps * words // cols
    num_col_blocks = num_words // cols
    # Column blocks past the grid's y limit continue in z; the extra programs
    # of the last z slice have no words.
    grid = (
        triton.cdiv(num_tokens, rows),
        min(num_col_blocks, _MAX_GRID_Y),
        triton.cdiv(num_col_blocks, _MAX_GRID_Y),
    )
    col_check = num_col_blocks % grid[1] != 0
    even = num_tokens % rows == 0 and not col_check
    asm, constraints = _ptx(backward, words, bounded)
    constexprs = (rows, cols, col_check, even, words, asm, constraints)
    device = tensors[0].device.index
    key = (
        kernel,
        device,
        num_words,
        rows,
        cols,
        col_check,
        even,
        words,
        bounded,
        warps,
        num_tokens > 2**31 - 1,
    )
    compiled = _COMPILED.get(key)
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        _COMPILED[key] = kernel[grid](
            *tensors,
            num_tokens,
            num_words,
            ROWS=rows,
            COLS=cols,
            COL_CHECK=col_check,
            EVEN=even,
            WORDS=words,
            ASM=asm,
            CONSTRAINTS=constraints,
            num_warps=warps,
            **_OPTIONS,
        )
        return
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # private to Triton; a public low-overhead launch API in Triton would
    # replace them.
    compiled.run(
        *grid,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,  # no launch metadata or hooks
        None,
        None,
        *tensors,
        num_tokens,
        num_words,
        *constexprs,
    )


def forward(gate_up_T2F: torch.Tensor, linear_beta: float | None) -> torch.Tensor:
    """native's output, a contiguous bf16 ``[T, F]``."""
    num_tokens, _, hidden_dim = gate_up_T2F.shape
    if hidden_dim % 2:
        return forward(_pad(gate_up_T2F), linear_beta)[:, :hidden_dim].contiguous()
    out_TF = gate_up_T2F.new_empty(num_tokens, hidden_dim)
    if out_TF.numel():
        _launch(
            _forward_kernel,
            False,
            (_aligned(gate_up_T2F), out_TF),
            num_tokens,
            hidden_dim // 2,
            linear_beta is not None,
        )
    return out_TF


def backward(
    grad_TF: torch.Tensor, gate_up_T2F: torch.Tensor, linear_beta: float | None
) -> torch.Tensor:
    """``gate_up_T2F``'s gradient for the output gradient ``grad_TF``, a
    contiguous bf16 ``[T, 2, F]``."""
    num_tokens, _, hidden_dim = gate_up_T2F.shape
    if hidden_dim % 2:
        grad_T2F = backward(_pad(grad_TF), _pad(gate_up_T2F), linear_beta)
        return grad_T2F[..., :hidden_dim].contiguous()
    grad_T2F = torch.empty_like(gate_up_T2F, memory_format=torch.contiguous_format)
    if grad_T2F.numel():
        _launch(
            _backward_kernel,
            True,
            (_aligned(grad_TF.contiguous()), _aligned(gate_up_T2F), grad_T2F),
            num_tokens,
            hidden_dim // 2,
            linear_beta is not None,
        )
    return grad_T2F
