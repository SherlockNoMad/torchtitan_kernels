# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``swiglu`` that match its native reference bit for bit
on the validated environment below.

Native (eager) runs two bf16 ops, each computing in fp32 and rounding its
result to bf16:

- ``s = silu(gate) = div.rn(g, 1 + expf(-g))``, CUDA's accurate ``expf``
  (libdevice's, without flushing denormals);
- ``out = s * up``.

Its backward (eager autograd), given the output gradient ``d``:
``grad_up = bf16(d * s)``, ``grad_s = bf16(d * up)``, and ATen's SiLU
backward ``grad_gate = bf16((grad_s * sig) * fma(g, 1 - sig, 1))`` with
``sig = div.rn(1, 1 + expf(-g))``: nvcc contracts ``1 + g * (1 - sig)`` into
an fma (the unfused sum differs from native at some subnormal ``grad_s``).

These kernels load bf16 pairs as int32 words and compute two elements per
instruction:

- ``expf(-g)``: libdevice's steps (``exact_div``), packed (f32x2).
- The divisions: ``div.rn``'s fast path (``exact_div``), with one reciprocal
  for both: ``rn = rcp.approx(-d)``, ``r1n = fma(rn, fma(d, rn, 1), rn)``;
  ``-silu = fma(r1n, fma(d, q0n, g), q0n)`` for ``q0n = fma(r1n, g, -0)``;
  ``-sig = fma(r1n, fma(d, r1n, 1), r1n)``. The negated steps keep the sign
  of a zero gate. For a bf16 gate with ``|g| < 87`` they are ``div.rn``, and
  expf's ``.sat`` is a no-op, so the fast path skips it.
- The bf16 products (``s * up``, ``d * s``, ``d * up``): ``mul.rn.bf16x2``.
  The fp32 product of two bf16 is exact, so rounding it to bf16 is one
  rounding of the exact product, as ``mul.rn.bf16x2`` rounds (NaN results
  are the canonical NaN either way).

Each thread runs one block of inline PTX over all its words: if any gate of
the block is ``|g| >= 87`` or NaN, the whole block takes the full path
(expf with ``.sat``, ``div.rn`` and ``rcp.rn`` per element), behind one
branch. One branch per thread, not per word: a branch inside the block ends
ptxas's scheduling region, and ptxas then issued the loads of the next words
only after the first word's math, with fewer bytes in flight.

A program takes ``rows x cols`` words of the ``[T, F / 2]`` word grid
(``cols`` the largest power of two up to 256 that divides ``F / 2``), so no
index is divided per element: a 1D grid, the program's row and column block
from one scalar division. Offsets are int64. Compiled without fp
contraction (``enable_fp_fusion=False``) and without flushing denormals
(``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0. The packed f32x2 arithmetic and ``mul.rn.bf16x2``
need sm_100 or newer (and the bits of ``ex2.approx`` and ``rcp.approx`` are
the GPU's).
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.exact_div import (
    _asm,
    _consts,
    _expf_pair,
    _expf_scalar,
)

_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
_MAX_COLS = 256  # words of a row per program
# Launch shapes, tuned on GB300 (they don't change the bits): (words per
# thread, warps per program). The forward of up to _SMALL_FORWARD words
# ([T, F / 2]) spreads them over more, smaller threads: its time is mostly
# latency there.
_FORWARD = (16, 1)
_SMALL_FORWARD = 2**22
_FORWARD_SMALL = (4, 4)
_BACKWARD = (8, 2)

_REGS = [
    ".reg .pred p;",
    ".reg .b64 gx, t, j, nf, r, ee, sc, d, rn, er, r1n, q0n, qn, sn, gs, om, A, B, C;",
    ".reg .b64 NC1, HALF, C252, MAGIC, K127, NL2E, NL2ELO, ONE, NZERO;",
    ".reg .f32 ra, rb, ea, eb, da, db, ga, gb, ta, jf, nff, rf, ef, scf, df;",
    ".reg .f32 qa, qb, sa, sb, ql, qh, cl, ch, gsa, gsb;",
    ".reg .b32 ja, jb, ji, gi, m, mh, a, sp, nu, gsw;",
]
_CONSTS = ["NC1", "HALF", "C252", "MAGIC", "K127", "NL2E", "NL2ELO", "ONE", "NZERO"]


def _unpack(word, lo, hi):
    # A word's two bf16 as fp32: a bf16 is an fp32's high half.
    return [
        "shl.b32 gi, %s, 16;" % word,
        "mov.b32 %s, gi;" % lo,
        "and.b32 gi, %s, 0xFFFF0000;" % word,
        "mov.b32 %s, gi;" % hi,
    ]


def _slow_block(gates):
    # p: some gate of the block has |g| >= 87 (bf16 0x42AE) or is NaN.
    s = []
    for i, g in enumerate(gates):
        if i == 0:
            s += ["and.b32 m, %s, 0x7FFF7FFF;" % g]
        else:
            s += ["and.b32 a, %s, 0x7FFF7FFF;" % g, "max.u16x2 m, m, a;"]
    return s + [
        "shr.b32 mh, m, 16;",
        "and.b32 m, m, 0xFFFF;",
        "max.u32 m, m, mh;",
        "setp.ge.u32 p, m, 0x42AE;",
    ]


def _fast(gate, sigmoid):
    # qn = -silu(g) and (if sigmoid) sn = -sigmoid(g) for the word's two
    # gates: expf without .sat and div.rn's fast path, exact for |g| < 87.
    s = _unpack(gate, "ga", "gb") + ["mov.b64 gx, {ga, gb};"] + _expf_pair()
    s += [
        "add.rn.f32x2 d, ee, ONE;",
        "mov.b64 {da, db}, d;",
        "neg.f32 da, da;",
        "neg.f32 db, db;",
        "rcp.approx.ftz.f32 ra, da;",
        "rcp.approx.ftz.f32 rb, db;",
        "mov.b64 rn, {ra, rb};",
        "fma.rn.f32x2 er, d, rn, ONE;",
        "fma.rn.f32x2 r1n, rn, er, rn;",
        "fma.rn.f32x2 q0n, r1n, gx, NZERO;",
        "fma.rn.f32x2 er, d, q0n, gx;",
        "fma.rn.f32x2 qn, r1n, er, q0n;",
    ]
    if sigmoid:
        s += ["fma.rn.f32x2 er, d, r1n, ONE;", "fma.rn.f32x2 sn, r1n, er, r1n;"]
    return s


def _full(gate, sigmoid):
    # _fast's qn and sn for any gates: libdevice's expf (with .sat), div.rn
    # and rcp.rn, one element at a time.
    s = []
    for g, q, sg in (("ga", "qa", "sa"), ("gb", "qb", "sb")):
        s += _unpack(gate, "ga", "gb") + _expf_scalar(g)
        s += ["add.rn.f32 df, ef, 0f3F800000;"]
        if sigmoid:
            s += ["rcp.rn.f32 %s, df;" % sg, "neg.f32 %s, %s;" % (sg, sg)]
        s += ["neg.f32 %s, %s;" % (g, g), "div.rn.f32 %s, %s, df;" % (q, g)]
    s += ["mov.b64 qn, {qa, qb};"]
    return s + (["mov.b64 sn, {sa, sb};"] if sigmoid else [])


def _neg_silu_bf16():
    # sp: the word of bf16(silu(g)), from qn = -silu(g)
    return [
        "mov.b64 {ql, qh}, qn;",
        "cvt.rn.bf16x2.f32 sp, qh, ql;",
        "neg.bf16x2 sp, sp;",
    ]


def _blocks(n, gate, word, sigmoid):
    # The fast path for every word, or the full path for every word.
    s = list(_REGS) + _consts(_CONSTS) + _slow_block([gate(k) for k in range(n)])
    s += ["@p bra FULL_${:uid};"]
    for k in range(n):
        s += _fast(gate(k), sigmoid) + word(k)
    s += ["bra.uni DONE_${:uid};", "FULL_${:uid}:"]
    for k in range(n):
        s += _full(gate(k), sigmoid) + word(k)
    return _asm(s + ["DONE_${:uid}:"])


def _forward_ptx(n):
    # $0..: output words; then n gate words, n up words.
    def word(k):
        return _neg_silu_bf16() + ["mul.rn.bf16x2 $%d, sp, $%d;" % (k, 2 * n + k)]

    return _blocks(n, lambda k: "$%d" % (n + k), word, sigmoid=False)


def _backward_ptx(n):
    # $0..: gate gradient words, then up gradient words; then n words each
    # of the output gradient, the gate and up.
    def d(k):
        return "$%d" % (2 * n + k)

    def gate(k):
        return "$%d" % (3 * n + k)

    def word(k):
        return (
            _neg_silu_bf16()
            + ["mul.rn.bf16x2 $%d, %s, sp;" % (n + k, d(k))]
            # -grad_s = bf16(d * -up), so B = -grad_s * -sig = grad_s * sig
            + ["neg.bf16x2 nu, $%d;" % (4 * n + k), "mul.rn.bf16x2 gsw, %s, nu;" % d(k)]
            + _unpack("gsw", "gsa", "gsb")
            + _unpack(gate(k), "ga", "gb")
            + [
                "mov.b64 gs, {gsa, gsb};",
                "mov.b64 gx, {ga, gb};",
                "add.rn.f32x2 om, sn, ONE;",
                "fma.rn.f32x2 A, gx, om, ONE;",
                "mul.rn.f32x2 B, gs, sn;",
                "mul.rn.f32x2 C, B, A;",
                "mov.b64 {cl, ch}, C;",
                "cvt.rn.bf16x2.f32 $%d, ch, cl;" % k,
            ]
        )

    return _blocks(n, gate, word, sigmoid=True)


# The inline PTX of each launch shape and its constraints (module constants,
# so a launch doesn't pass them).
_FORWARD_PTX = tl.constexpr(_forward_ptx(_FORWARD[0]))
_FORWARD_SMALL_PTX = tl.constexpr(_forward_ptx(_FORWARD_SMALL[0]))
_BACKWARD_PTX = tl.constexpr(_backward_ptx(_BACKWARD[0]))
# Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
_FORWARD_CONSTRAINTS = tl.constexpr(
    ",".join(["=&r"] * _FORWARD[0] + ["r"] * 2 * _FORWARD[0])
)
_FORWARD_SMALL_CONSTRAINTS = tl.constexpr(
    ",".join(["=&r"] * _FORWARD_SMALL[0] + ["r"] * 2 * _FORWARD_SMALL[0])
)
_BACKWARD_CONSTRAINTS = tl.constexpr(
    ",".join(["=&r"] * 2 * _BACKWARD[0] + ["r"] * 3 * _BACKWARD[0])
)
_FORWARD_WORDS = tl.constexpr(_FORWARD[0])
_FORWARD_SMALL_WORDS = tl.constexpr(_FORWARD_SMALL[0])
_BACKWARD_WORDS = tl.constexpr(_BACKWARD[0])


@triton.jit
def _tile(T, W, ROWS: tl.constexpr, COLS: tl.constexpr):
    # The program's rows x cols words: their row indices (int64) and columns,
    # and whether each row exists.
    num_col_blocks = W // COLS
    pid = tl.program_id(0)
    row_block = pid // num_col_blocks
    col_block = pid - row_block * num_col_blocks
    rows = row_block.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = col_block * COLS + tl.arange(0, COLS)
    return rows[:, None], cols[None, :], (rows < T)[:, None]


@triton.jit
def _forward_kernel(
    GATE_UP,
    HIDDEN,
    T,
    W,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    EVEN: tl.constexpr,
    WORDS: tl.constexpr,
):
    # As int32 words: GATE_UP [T, 2, W] (gate, then up), HIDDEN [T, W].
    rows, cols, mask = _tile(T, W, ROWS, COLS)
    gate = GATE_UP.to(tl.pointer_type(tl.int32)) + rows * (2 * W) + cols
    out = HIDDEN.to(tl.pointer_type(tl.int32)) + rows * W + cols
    if EVEN:
        g = tl.load(gate)
        u = tl.load(gate + W)
    else:
        g = tl.load(gate, mask=mask)
        u = tl.load(gate + W, mask=mask)
    if WORDS == _FORWARD_SMALL_WORDS:
        o = tl.inline_asm_elementwise(
            _FORWARD_SMALL_PTX,
            _FORWARD_SMALL_CONSTRAINTS,
            [g, u],
            dtype=tl.int32,
            is_pure=True,
            pack=WORDS,
        )
    else:
        tl.static_assert(WORDS == _FORWARD_WORDS)
        o = tl.inline_asm_elementwise(
            _FORWARD_PTX,
            _FORWARD_CONSTRAINTS,
            [g, u],
            dtype=tl.int32,
            is_pure=True,
            pack=WORDS,
        )
    if EVEN:
        tl.store(out, o)
    else:
        tl.store(out, o, mask=mask)


@triton.jit
def _backward_kernel(
    GRAD_HIDDEN,
    GATE_UP,
    GRAD_GATE_UP,
    T,
    W,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    EVEN: tl.constexpr,
    WORDS: tl.constexpr,
):
    # As int32 words: GRAD_HIDDEN [T, W], GATE_UP and GRAD_GATE_UP [T, 2, W].
    tl.static_assert(WORDS == _BACKWARD_WORDS)
    rows, cols, mask = _tile(T, W, ROWS, COLS)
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
        _BACKWARD_PTX,
        _BACKWARD_CONSTRAINTS,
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


def covers(gate_up_T2F: torch.Tensor) -> bool:
    """Whether these kernels take ``gate_up_T2F``: a contiguous bf16 CUDA
    ``[T, 2, F]`` (any T and F)."""
    return (
        gate_up_T2F.dim() == 3
        and gate_up_T2F.shape[1] == 2
        and gate_up_T2F.dtype == torch.bfloat16
        and gate_up_T2F.is_cuda
        and gate_up_T2F.is_contiguous()
    )


def _aligned(x: torch.Tensor) -> torch.Tensor:
    # A contiguous bf16 tensor the kernels read as int32 words (pairs): copied
    # first if it starts off a 4-byte boundary.
    return x.clone() if x.data_ptr() % 4 else x


def _launch(kernel, shape, tensors, num_tokens, num_words):
    words, warps = shape
    # cols: the largest power of two up to _MAX_COLS that divides num_words
    cols = min(num_words & -num_words, _MAX_COLS)
    rows = 32 * warps * words // cols
    grid = (triton.cdiv(num_tokens, rows) * (num_words // cols),)
    kernel[grid](
        *tensors,
        num_tokens,
        num_words,
        ROWS=rows,
        COLS=cols,
        EVEN=num_tokens % rows == 0,
        WORDS=words,
        num_warps=warps,
        **_OPTIONS,
    )


def _pad(x: torch.Tensor) -> torch.Tensor:
    # x with one more (zero) column: an odd F runs as F + 1 (no model's F is
    # odd).
    return torch.nn.functional.pad(x, (0, 1))


def forward(gate_up_T2F: torch.Tensor) -> torch.Tensor:
    """native's output, a contiguous bf16 ``[T, F]``."""
    num_tokens, _, hidden_dim = gate_up_T2F.shape
    if hidden_dim % 2:
        return forward(_pad(gate_up_T2F))[:, :hidden_dim].contiguous()
    out_TF = torch.empty(
        num_tokens, hidden_dim, dtype=gate_up_T2F.dtype, device=gate_up_T2F.device
    )
    if out_TF.numel():
        num_words = hidden_dim // 2
        _launch(
            _forward_kernel,
            _FORWARD_SMALL if num_tokens * num_words <= _SMALL_FORWARD else _FORWARD,
            (_aligned(gate_up_T2F), out_TF),
            num_tokens,
            num_words,
        )
    return out_TF


def backward(grad_TF: torch.Tensor, gate_up_T2F: torch.Tensor) -> torch.Tensor:
    """``gate_up_T2F``'s gradient for the output gradient ``grad_TF``, a
    contiguous bf16 ``[T, 2, F]``."""
    num_tokens, _, hidden_dim = gate_up_T2F.shape
    if hidden_dim % 2:
        grad_T2F = backward(_pad(grad_TF), _pad(gate_up_T2F))
        return grad_T2F[..., :hidden_dim].contiguous()
    grad_T2F = torch.empty_like(gate_up_T2F, memory_format=torch.contiguous_format)
    if grad_T2F.numel():
        _launch(
            _backward_kernel,
            _BACKWARD,
            (_aligned(grad_TF.contiguous()), _aligned(gate_up_T2F), grad_T2F),
            num_tokens,
            hidden_dim // 2,
        )
    return grad_T2F
