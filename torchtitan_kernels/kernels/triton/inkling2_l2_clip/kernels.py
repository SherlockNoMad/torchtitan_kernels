# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``inkling2_l2_clip`` that match its native reference bit
for bit on the validated environment below.

Dims: T tokens, H heads, W row width, R = T * H rows, C = H * W columns of a
token. Row (t, h) of ``x`` is ``x[t, h, :]``; ``scale[h, :]`` scales it.

Native computes, per row, in fp32 (``thr`` and ``eps`` = 1e-6 rounded to
fp32, as ATen takes a Python float):

- ``y = xf * sf`` (``xf = x.float()``, ``sf = scale.float()``; ``y = xf``
  unscaled), ``norm = sqrt.rn(sum(y * y))``, ``inv = div.rn(1, norm + eps)``,
  ``r = inv * thr``, ``c = clamp(r, max=1)`` (NaN stays NaN) and
  ``out = fl(y * c)`` rounded to x's dtype.
- The backward, from ``g = float(dy)``: ``gc = sum(g * y)``, ``g_inv =
  where(r < 1, gc, +0) * thr``, ``g_norm = (-g_inv) * (inv * inv)``
  (reciprocal's backward), ``ratio = div.rn(y, norm)``, +0 where ``norm ==
  0`` (``vector_norm``'s backward), ``g_y = g * c + g_norm * ratio``; then
  ``dx = fl(g_y * sf)`` (``g_y`` unscaled) in x's dtype, and ``dscale``
  the sum over T of ``g_y * xf`` in scale's dtype.

These kernels reproduce every rounding, and the orders of ATen's reductions:

- Each row's sums (``vector_norm``'s, and the clip factor's gradient over the
  ``g * y`` products) add in ATen's row-reduction order: at W = 128, 32 lanes
  of 4 adjacent values (each from +0, chained ``((a0 + a1) + a2) + a3``),
  then a halving tree over the lanes (``row_sum_order``'s ``lane_chain`` and
  ``lane_tree``); at W <= 32, one value per lane, from +0, and a halving
  tree over W lanes. ATen picks those lanes at every row count, so a row's
  results don't depend on the batch. The +0 start turns a -0 sum into +0.
- A forward that autograd records keeps each row's fp32 norm for the
  backward (as Inductor's compiled native does), which recomputes the rest
  from it; one without a gradient writes only the output.
- ``ratio`` is ``div.rn`` bit for bit: its fast path with one reciprocal step
  per row and packed (f32x2) quotient steps, and ``div.rn`` itself where an
  operand leaves the range in which the fast path is exact (``_ratio``).
- ``dscale`` sums over T in the order of ATen's sum over dim 0 of the
  contiguous fp32 ``[T, C]`` products (``kernels/triton/column_sum_order.py``):
  the backward's programs are ATen's CTAs. Each owns whole rows of its
  columns (a column block is whole heads), so it computes each row's
  gradient, writes ``dx`` and adds ``g_y * xf`` into the accumulators ATen
  would, reading x and dy once. A small kernel adds the CTAs' results.
- The forward and the unscaled backward read each row as two halves, which
  puts a row's halves in one thread (``_row_sum_halves``).

No op contracts into an fma (``enable_fp_fusion=False``), and denormals are
kept (``enable_reflect_ftz=False``; ``sqrt_rn``, ``div_rn``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. The orders belong to ATen's reductions (and
``dscale``'s to the GPU's SM count); other torch builds or GPUs can change
them.
"""

import numpy as np
import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree, tree

# torchtitan's _clip adds this to the norm.
_EPS = 1e-6
# Row widths whose sum order is modeled: 128 (Inkling 2's head dim), and one
# value per lane up to 32 (its relative-state width 16; the debug flavors' 4
# and 16).
WIDTHS = (4, 8, 16, 32, 128)
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

# vector_norm's backward divides each y by its row's norm. div.rn's fast path
# (as ptxas expands it) splits: its reciprocal step once per row
# (_rcp_fast), its quotient step per element (q0 = r1 y, q = fma(r1,
# fma(-norm, q0, y), q0)), with div.rn itself, four elements at a time behind
# one branch, where an operand leaves the range in which the fast path is
# exact: norm in [2**-25, 2**25] and |y| in [2**-75, 2**100), the range
# microbatch_load_balance_local_stats's kernels checked against div.rn on
# GB300. Every |y| is at most its norm (rounding up), so only small |y| (and
# zeros, whose sign the fast path loses) need a check.
_FAST_D_MIN = tl.constexpr(2.0**-25)
_FAST_D_MAX = tl.constexpr(2.0**25)
_FAST_Y_MIN = tl.constexpr(2.0**-75)


def _ratio_asm() -> str:
    # $0..$3 = div.rn(y, d), +0 where d = 0, from y, -d, r1, lo at $(4 + 4 j
    # + k): the fast path, two elements per packed (f32x2) instruction,
    # unless an |y| >= lo fails (always for d = 0), then the slow path for
    # all four.
    fast, test, slow = [], [], []
    for k in range(0, 4, 2):
        y, nd, r1 = ((f"${4 + 4 * j + k}", f"${5 + 4 * j + k}") for j in range(3))
        fast += [
            "mov.b64 yy, {%s, %s};" % y,
            "mov.b64 nn, {%s, %s};" % nd,
            "mov.b64 rr, {%s, %s};" % r1,
            "mul.rn.f32x2 q0, rr, yy;",
            "fma.rn.f32x2 e, nn, q0, yy;",
            "fma.rn.f32x2 q, rr, e, q0;",
            "mov.b64 {$%d, $%d}, q;" % (k, k + 1),
        ]
    for k in range(4):
        y, nd, lo = (f"${4 + 4 * j + k}" for j in (0, 1, 3))
        test += [f"abs.f32 a, {y};", f"setp.ge.f32 r{k}, a, {lo};"]
        slow += [
            f"neg.f32 d, {nd};",
            f"div.rn.f32 ${k}, {y}, d;",
            "setp.eq.f32 z, d, 0f00000000;",
            f"selp.f32 ${k}, 0f00000000, ${k}, z;",
        ]
    test += ["and.pred r0, r0, r1;", "and.pred r2, r2, r3;", "and.pred p, r0, r2;"]
    body = fast + test + ["@p bra DONE_${:uid};"] + slow + ["DONE_${:uid}:"]
    regs = [
        ".reg .pred p, r0, r1, r2, r3, z;",
        ".reg .f32 d, a;",
        ".reg .b64 yy, nn, rr, q0, e, q;",
    ]
    return "{\n" + "\n".join(regs + body) + "\n}"


_RATIO_ASM = tl.constexpr(_ratio_asm())


@triton.jit
def _rcp_fast(d):
    # div.rn.f32's fast-path reciprocal of d: r0 = MUFU.RCP(d),
    # r1 = fma(r0, fma(-d, r0, 1), r0)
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


@triton.jit
def _ratio(y, norm, r1, lo):
    # [N, W] vector_norm's backward ratio, div.rn(y, norm) (+0 where norm =
    # 0), for each row's norm [N, 1], r1 = _rcp_fast(norm) and lo =
    # _ratio_lo(norm), bit for bit
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    return tl.inline_asm_elementwise(
        _RATIO_ASM,
        "=&f,=&f,=&f,=&f," + ",".join(["f"] * 16),
        [y, -norm, r1, lo],
        dtype=tl.float32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _ratio_lo(norm):
    # _ratio's lo: NaN where norm is out of range, which no |y| reaches
    # (every element then takes the slow path)
    in_range = (norm >= _FAST_D_MIN) & (norm <= _FAST_D_MAX)
    return tl.where(in_range, _FAST_Y_MIN, float("nan"))


@triton.jit
def _row_sum(v, N: tl.constexpr, W: tl.constexpr):
    # [N, W] -> [N]: ATen's sum of each row, without the +0 start
    if W == 128:
        return lane_tree(lane_chain(v, N, 32, 4), N, 32)
    else:
        return tree(v, N, W)


@triton.jit
def _row_sum_halves(lo, hi, N: tl.constexpr, W: tl.constexpr):
    # _row_sum of rows read as two halves [N, W / 2]. ATen's lanes l and
    # l + L / 2 (L lanes) hold the same positions of the two halves, and its
    # halving tree adds them first: a thread holding both halves adds them
    # without a shuffle, and has twice the values of a row to spread each
    # row's work over.
    if W == 128:
        return tree(lane_chain(lo, N, 16, 4) + lane_chain(hi, N, 16, 4), N, 16)
    else:
        return tree(lo + hi, N, W // 2)


@triton.jit
def _factor(norm, eps, thr):
    # each row's norm [N, 1] -> inv, r, c
    inv = tl.math.div_rn(1.0, norm + eps)
    r = inv * thr
    c = tl.where(r > 1.0, 1.0, r)  # clamp(max=1) keeps NaN
    return inv, r, c


@triton.jit
def _grad_terms(gc, norm, eps, thr):
    # Each row's terms of y's gradient [N, 1], from gc = sum(g * y) (ATen's
    # order, without the +0 start) and the forward's norm: c, g_norm and
    # _ratio's r1 and lo. Per-row values stay [N, 1], so the compiler keeps
    # one copy of each.
    inv, r, c = _factor(norm, eps, thr)
    # ATen adds each product to +0 first, so its sum is never -0; so is this
    # one plus +0 (they differ at most in the sign of a zero sum).
    g_inv = tl.where(r < 1.0, gc + 0.0, 0.0) * thr
    g_norm = -g_inv * (inv * inv)
    return c, g_norm, _rcp_fast(norm), _ratio_lo(norm)


@triton.jit
def _load(ptr, mask):
    # a tensor read once: 0 where masked, evicted from L2 first
    return tl.load(ptr, mask=mask, other=0.0, eviction_policy="evict_first")


@triton.jit
def _forward_kernel(
    X,
    S,
    OUT,
    NORM,
    R,
    eps,
    thr,
    H: tl.constexpr,
    W: tl.constexpr,
    BM: tl.constexpr,
    SCALED: tl.constexpr,
    SAVE_NORM: tl.constexpr,
):
    # rows [row0, row0 + BM), whole, each read as two halves
    HW: tl.constexpr = W // 2
    row0 = tl.program_id(0).to(tl.int64) * BM
    rows = row0 + tl.arange(0, BM)
    mask = (rows < R)[:, None]
    cols = tl.arange(0, HW)[None, :]
    off = rows[:, None] * W + cols
    y_lo = _load(X + off, mask).to(tl.float32)
    y_hi = _load(X + off + HW, mask).to(tl.float32)
    if SCALED:
        # each row's head, in 32 bits from the block's first
        head = ((row0 % H).to(tl.int32) + tl.arange(0, BM)) % H
        s_off = head[:, None] * W + cols
        s_lo = tl.load(S + s_off, mask=mask, other=0.0, eviction_policy="evict_last")
        s_hi = tl.load(
            S + s_off + HW, mask=mask, other=0.0, eviction_policy="evict_last"
        )
        y_lo = y_lo * s_lo.to(tl.float32)
        y_hi = y_hi * s_hi.to(tl.float32)
    # squares are never -0: no +0 start needed
    norm = tl.sqrt_rn(_row_sum_halves(y_lo * y_lo, y_hi * y_hi, BM, W))[:, None]
    _, _, c = _factor(norm, eps, thr)
    tl.store(OUT + off, (y_lo * c).to(OUT.dtype.element_ty), mask=mask)
    tl.store(OUT + off + HW, (y_hi * c).to(OUT.dtype.element_ty), mask=mask)
    if SAVE_NORM:
        tl.store(NORM + rows[:, None], norm, mask=mask)


@triton.jit
def _backward_rows_kernel(
    DY,
    X,
    NORM,
    DX,
    R,
    eps,
    thr,
    W: tl.constexpr,
    BM: tl.constexpr,
):
    # Unscaled: dx = g_y, rows [pid * BM, pid * BM + BM), each read as two
    # halves
    HW: tl.constexpr = W // 2
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    mask = (rows < R)[:, None]
    off = rows[:, None] * W + tl.arange(0, HW)[None, :]
    y_lo = _load(X + off, mask).to(tl.float32)
    y_hi = _load(X + off + HW, mask).to(tl.float32)
    g_lo = _load(DY + off, mask).to(tl.float32)
    g_hi = _load(DY + off + HW, mask).to(tl.float32)
    norm = _load(NORM + rows[:, None], mask)
    gc = _row_sum_halves(g_lo * y_lo, g_hi * y_hi, BM, W)[:, None]
    c, g_norm, r1, lo = _grad_terms(gc, norm, eps, thr)
    # A row of norm 0 (zeros, or squares that all underflow) takes _ratio's
    # fast path, then its ratio is set to +0: a branch to div.rn's slow path
    # (cold code) would cost the launch about 2 us at a few thousand tokens.
    # In the columns kernel the select costs more than it saves.
    zero = norm == 0.0
    lo = tl.where(zero, 0.0, lo)
    dx_lo = g_lo * c + g_norm * tl.where(zero, 0.0, _ratio(y_lo, norm, r1, lo))
    dx_hi = g_hi * c + g_norm * tl.where(zero, 0.0, _ratio(y_hi, norm, r1, lo))
    tl.store(DX + off, dx_lo.to(DX.dtype.element_ty), mask=mask)
    tl.store(DX + off + HW, dx_hi.to(DX.dtype.element_ty), mask=mask)


@triton.jit
def _backward_columns_kernel(
    DY,
    X,
    S,
    NORM,
    DX,
    PART,
    row0,
    n,
    stride,
    part_strides,
    eps,
    thr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    STAGES: tl.constexpr,
):
    # CTA z of ATen's column sum of g_y * xf over the piece's n tokens (from
    # row0), for columns [cb * CB, cb * CB + CB) (whole heads): warp y adds
    # tokens y + z * BH + (4 j + i) * stride into accumulator i. Step j takes
    # the 4 BH tokens' rows as one [4 BH * NH, W] block, row (i * BH + y) * NH
    # + hh for head hh of the block (CB = NH * W contiguous columns per
    # token), computes their gradients and writes dx.
    NH: tl.constexpr = CB // W
    NR: tl.constexpr = 4 * BH * NH
    row = tl.arange(0, NR).to(tl.int64)
    k = row // NH
    head = tl.program_id(0) * NH + row % NH
    cols = head[:, None] * W + tl.arange(0, W)[None, :]
    hmask = (head < H)[:, None]
    s = tl.load(S + cols, mask=hmask, other=0.0).to(tl.float32)
    z = tl.program_id(1)
    tokens = row0 + z * BH + (k % BH) + (k // BH) * stride
    end = row0 + n
    acc = tl.zeros([NR, W], tl.float32)
    for j in tl.range(0, tl.cdiv(n, 4 * stride), num_stages=STAGES):
        t = tokens + j * (4 * stride)
        mask = (t < end)[:, None] & hmask
        off = t[:, None] * C + cols
        xf = _load(X + off, mask).to(tl.float32)
        g = _load(DY + off, mask).to(tl.float32)
        norm = _load(NORM + (t * H + head)[:, None], mask)
        y = xf * s
        gc = _row_sum(g * y, NR, W)[:, None]
        c, g_norm, r1, lo = _grad_terms(gc, norm, eps, thr)
        gy = g * c + g_norm * _ratio(y, norm, r1, lo)
        tl.store(DX + off, (gy * s).to(DX.dtype.element_ty), mask=mask)
        # masked tokens give +-0 products, which leave an accumulator
        # unchanged (it never holds -0)
        acc += gy * xf
    acc = tl.reshape(acc, [4 * BH, CB])  # row i * BH + y, column hh * W + w
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    a = tl.reshape(
        tl.permute(tl.reshape(acc, [2, 2, BH, CB]), (2, 3, 0, 1)), [BH, CB, 2, 2]
    )
    lo, hi = tl.split(a)  # i = 0, 2 and i = 1, 3 (i = 2 q + p, split on p)
    a0, a2 = tl.split(lo)
    a1, a3 = tl.split(hi)
    store_partials(PART, a0, a1, a2, a3, z, cols, cols < C, part_strides, BH, CB)


def covers(x: torch.Tensor, scale: torch.Tensor | None) -> bool:
    """Whether these kernels take the inputs: a contiguous bf16 or fp32 ``x``
    ``[T, H, W]`` (T >= 1, W in ``WIDTHS``), 16-byte aligned if fp32 and
    unscaled (native then reads x itself, 4 values per lane at W = 128), and
    ``scale`` None or a contiguous bf16 or fp32 ``[H, W]``, on one CUDA
    device."""
    dtypes = (torch.bfloat16, torch.float32)
    if not (
        x.dim() == 3
        and x.dtype in dtypes
        and x.shape[0] >= 1
        and x.shape[1] >= 1
        and x.shape[2] in WIDTHS
        and x.is_cuda
        and x.is_contiguous()
    ):
        return False
    if scale is None:
        return x.dtype == torch.bfloat16 or x.data_ptr() % 16 == 0
    return (
        scale.dtype in dtypes
        and scale.shape == x.shape[1:]
        and scale.device == x.device
        and scale.is_contiguous()
    )


def _fp32(v: float) -> float:
    # a Python float rounded to fp32, as ATen takes it
    return float(np.float32(v))


# Launch shapes, tuned on GB300 at 16k tokens, for W = 128 and for W <= 32;
# they don't change the bits.
# Forward and unscaled backward: (rows per program, warps).
_FORWARD = {True: (32, 4), False: (128, 4)}
# The forward on few rows (an RL generator's decode and small prefill
# batches): half the rows per program, so twice the programs share the
# latency of a launch that doesn't fill the GPU. (rows per program, warps, up
# to this many rows)
_FORWARD_FEW = {True: (16, 4, 6144), False: (64, 4, 49152)}
_BACKWARD_ROWS = {True: (8, 2), False: (64, 2)}
# Scaled backward: (columns per program, at most C; warps; pipeline stages,
# which keep several steps' loads in flight)
_COLUMNS = {True: (128, 8, 4), False: (128, 4, 4)}


def forward(
    x: torch.Tensor, scale: torch.Tensor | None, *, threshold: float, save_norm: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, norm_R)``: the output and, if ``save_norm``, each row's fp32
    norm for the backward (else an empty tensor)."""
    num_tokens, num_heads, width = x.shape
    num_rows = num_tokens * num_heads
    out = torch.empty_like(x)
    norm = x.new_empty(num_rows if save_norm else 0, dtype=torch.float32)
    rows, warps, few = _FORWARD_FEW[width == 128]
    if num_rows > few:
        rows, warps = _FORWARD[width == 128]
    _forward_kernel[(triton.cdiv(num_rows, rows),)](
        x,
        x if scale is None else scale,
        out,
        norm,
        num_rows,
        _fp32(_EPS),
        _fp32(threshold),
        H=num_heads,
        W=width,
        BM=rows,
        SCALED=scale is not None,
        SAVE_NORM=save_norm,
        num_warps=warps,
        **_OPTIONS,
    )
    return out, norm


def backward_unscaled(
    grad: torch.Tensor, x: torch.Tensor, norm: torch.Tensor, *, threshold: float
) -> torch.Tensor:
    """x's gradient from a contiguous output gradient and ``forward``'s norms,
    unscaled."""
    num_tokens, num_heads, width = x.shape
    num_rows = num_tokens * num_heads
    grad_x = torch.empty_like(x)
    rows, warps = _BACKWARD_ROWS[width == 128]
    _backward_rows_kernel[(triton.cdiv(num_rows, rows),)](
        grad,
        x,
        norm,
        grad_x,
        num_rows,
        _fp32(_EPS),
        _fp32(threshold),
        W=width,
        BM=rows,
        num_warps=warps,
        **_OPTIONS,
    )
    return grad_x


def backward_scaled(
    grad: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    norm: torch.Tensor,
    *,
    threshold: float,
    grad_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(grad_x, grad_scale)`` from a contiguous output gradient and
    ``forward``'s norms; ``grad_scale`` in ``grad_dtype`` (default: scale's
    dtype; fp32 for a bf16 scale cast to fp32 outside the op)."""
    grad_dtype = scale.dtype if grad_dtype is None else grad_dtype
    num_tokens, num_heads, width = x.shape
    channels = num_heads * width
    device = x.device
    grad_x = torch.empty_like(x)
    pieces = row_pieces(num_tokens, channels, element_size=4)
    # One piece: the last step stores in grad_dtype (rounding as .to()
    # does); more add their sums in fp32 first, as ATen does.
    sums = torch.empty(
        1,
        channels,
        device=device,
        dtype=grad_dtype if len(pieces) == 1 else torch.float32,
    )
    block, warps, stages = _COLUMNS[width == 128]
    block = min(block, triton.next_power_of_2(channels))
    for p, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, channels, device)
        part = partials(1, channels, height, ctas, device)
        _backward_columns_kernel[(triton.cdiv(channels, block), ctas)](
            grad,
            x,
            scale,
            norm,
            grad_x,
            part,
            row0,
            n,
            stride,
            part.stride(),
            _fp32(_EPS),
            _fp32(threshold),
            C=channels,
            H=num_heads,
            W=width,
            BH=height,
            CB=block,
            STAGES=stages,
            num_warps=warps,
            **_OPTIONS,
        )
        combine(part, sums, ctas, accumulate=p > 0)
    return grad_x, sums.view(num_heads, width).to(grad_dtype)
