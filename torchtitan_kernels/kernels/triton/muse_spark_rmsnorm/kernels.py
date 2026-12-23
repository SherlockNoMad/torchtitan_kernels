# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``muse_spark_rmsnorm`` that match its native reference
bit for bit on the validated environment below.

Native (eager) rounds the gain-centered weight ``weight + gain_center`` to the
weight's dtype and casts it to x's (ATen elementwise kernels), then runs
torch's native CuTe-DSL RMSNorm (torch._native) on x with that weight, or
without one. Its backward runs that kernel's input and weight gradients; the
weight gradient, in x's dtype, is cast back to the weight's. These kernels
fold the weight's roundings into the norm and reproduce the norm's arithmetic
order exactly (``kernels/triton/rmsnorm_order.py``; 16-byte vectors, so 8
bf16 or 4 fp32 elements per vector):

- forward: each lane's fma chain over ``(x, x)``, the lanes' halving trees,
  ``rstd = rsqrt.approx.ftz(div.rn(s, D) + eps)`` and
  ``out = (x * rstd) * w``. It also writes ``w``, the effective weight in
  x's dtype, for the backward;
- input gradient: the chain over ``(x * rstd, dy * w)`` (``dy`` without a
  weight), ``mean = div.rn(s, D)``, and the fused kernel's contraction of
  ``(dy * w - (x * rstd) * mean) * rstd``: ``fma(dy, w, -((x * rstd) *
  mean)) * rstd`` with a weight, ``fma(-(x * rstd), mean, dy) * rstd``
  without one;
- weight gradient: native's persistent grid of ``weight_grad_programs``
  programs, one row per step (the covered D take a whole row per tile): program
  ``b`` adds ``fma(dy, x * rstd, acc)`` over rows ``b, b + programs, ...``
  from +0, and ``reduce_rows_kernel`` sums the programs' partials in native's
  order, rounded once to x's dtype, then to the weight's.

Each kernel can split each lane's vectors over ``H`` groups of warps: group
``h`` holds vectors ``h J .. h J + J - 1`` of every lane, and each lane's
chain runs in ``H`` passes, pass ``p`` continuing it from where pass
``p - 1`` left it in group ``p - 1``. Every group runs every pass (the other
groups' results are dropped), so the bits are the unsplit chain's.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    reduce_rows_kernel,
    reduce_rows_layout,
    row_sum,
    rsqrt_approx_ftz,
    vector_width,
    weight_grad_programs,
)

# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own. div.rn keeps denormals, as native's division.
_LAUNCH = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# The row widths covered: native's backward holds at least 64 bytes of a row
# per lane (it then reloads dy * w from shared memory, which sets the input
# gradient's contraction, and takes a whole row per tile), and rows up to
# 32 KiB (no CTA cluster in either direction).
_MIN_LANE_BYTES = 64
_MAX_ROW_BYTES = 32 * 1024
# The weighted backward keeps the next row and the weight in registers while
# each thread holds at most this many elements of a row (tuned on GB300 at
# the models' D: past it, registers spill or allow one program per SM); past
# it, it prefetches the next row into L2 and reads the weight from cache.
_MAX_ELEMENTS_IN_REGISTERS = 16
# The forward's launch shape, by x's element size and whether there is a
# weight (tuned on GB300 at the models' D inside a training step and alone):
# - each thread's vectors of a lane;
# - a register cap that fits more rows per SM, where the kernel shares the
#   SMs with FSDP's copies: five 256-thread rows per SM at fp32 D = 8192
#   (nine 128-thread rows at bf16 without a weight);
# - whether the rows go last first: faster after the residual add that writes
#   the fp32 stream, slower after the matmul that writes pre_expert_norm's
#   input (which fits in L2);
# - how each thread reads the weight: with x, before the sum of squares
#   (_W_WITH_X: its latency hides behind x's, for registers that leave fewer
#   rows per SM), or after the sum, so many vectors at a time, each group's
#   loads in flight together before the group's outputs are stored. (A load
#   can't be issued before an earlier store: read one vector at a time
#   between the stores, each read waited for the one before, up to 3 us at
#   1k rows.)
_W_WITH_X = 0
_FORWARD_SHAPES = {
    (4, True): (8, 48, True, 2),
    (4, False): (8, 48, True, _W_WITH_X),
    (2, True): (4, None, False, 1),
    (2, False): (8, None, True, _W_WITH_X),
}
# fp32 x with fewer rows than this per SM (decode, the RL generator's row
# counts) takes eight of a lane's vectors per thread, no cap, the rows in
# order and the weight read with x: there latency, not rows in flight, sets
# the time, and the shape above is up to 2 us slower below it (measured
# crossover on GB300: 1280 to 1520 rows).
_MIN_FP32_ROWS_PER_SM = 10
_FEW_FP32_ROWS_SHAPE = (8, None, False, _W_WITH_X)
# bf16 x with a weight and fewer rows per SM than the first count: the
# shape above with the weight read with x; than the second: capped at 40
# registers, which fits six 256-thread rows per SM at D = 8192 (twelve
# 128-thread rows at D = 4096), the weight read two vectors at a time.
# Right after a run of GEMMs (the GPU at its power cap, as in a training
# step) that is 3% to 9% faster than the shape above at 4k to 64k rows;
# from the second count (D = 8192 from 24k rows on GB300) its sixth row
# slows streaming back to back by up to 1.3%, so the many rows take the
# shape above.
_BF16_WEIGHTED_ROWS_PER_SM = (2, 128)
_FEW_BF16_WEIGHTED_ROWS_SHAPES = (
    (4, None, False, _W_WITH_X),
    (4, 40, False, 2),
)
# bf16 x with a weight and more rows than one wave of its capped shape above
# (the CTAs its cap fits per SM, on every SM) but no more than one wave
# of this one: a whole lane's vectors per thread under a cap that fits seven
# 128-thread rows per SM at D = 8192 (fourteen 64-thread rows at D = 4096),
# the weight read four vectors at a time. A second wave of a few rows costs
# more than the larger rows (on GB300: D = 8192 at 913 to 1064 rows, D =
# 4096 at 1825 to 2128).
_ONE_WAVE_BF16_WEIGHTED_SHAPE = (8, 72, False, 4)
_REGISTERS_PER_SM = 65536


@triton.jit
def _split_cols(j, H: tl.constexpr, J: tl.constexpr, L: tl.constexpr, V: tl.constexpr):
    # [H, L, V]: lane l's vector h J + j in group h
    h = tl.arange(0, H)[:, None, None]
    lane = tl.arange(0, L)[None, :, None]
    return ((h * J + j) * L + lane) * V + tl.arange(0, V)[None, None, :]


@triton.jit
def _pick(s, h, H: tl.constexpr):
    # s[h] of s [H, L], exactly: the other entries add +0, and a chain that
    # starts at +0 never reaches -0
    return tl.sum(tl.where(tl.arange(0, H)[:, None] == h, s, 0.0), axis=0)


@triton.jit
def _prefetch_l2(ptrs):
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [ptrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _lane_chains(
    a, b, H: tl.constexpr, J: tl.constexpr, L: tl.constexpr, V: tl.constexpr
):
    # [1, L]: each lane's fma chain over its vectors' (a, b), tuples of J
    # [H, L, V] blocks (_split_cols); pass p continues from group p - 1's.
    s = tl.zeros([H, L], tl.float32)
    for p in tl.static_range(H):
        if p > 0:
            s = tl.zeros([H, L], tl.float32) + _pick(s, p - 1, H)[None, :]
        for j in tl.static_range(J):
            s = fma_chain(a[j], b[j], s, H, L, V)
    if H > 1:
        s = _pick(s, H - 1, H)[None, :]
    return s


@triton.jit
def _forward_kernel(
    X,
    W,
    OUT,
    RSTD,
    W_EFF,
    gain_center,
    eps,
    T,
    D: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    J: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    REVERSE: tl.constexpr,
    W_APART: tl.constexpr,
    W_GROUP: tl.constexpr,
):
    # One row per program; REVERSE: the last row first (the rows the kernel
    # before wrote last are still in L2, and the rows written last here are
    # the ones the next kernel reads first). W_GROUP: 0 reads the weight with
    # x, before the sum; g > 0 after it, g vectors at a time, each group's
    # loads before the group's stores (a load after a store can't be issued
    # before it).
    row = tl.program_id(0)
    if REVERSE:
        row = T - 1 - row
    offs = row.to(tl.int64) * D
    xs = ()
    ws = ()
    for j in tl.static_range(J):
        col = _split_cols(j, H, J, L, V)
        xs = xs + (tl.load(X + offs + col, mask=col < D, other=0.0).to(tl.float32),)
        if HAS_WEIGHT and W_GROUP == 0:
            ws = ws + (tl.load(W + col, mask=col < D, other=0.0),)
    s = _lane_chains(xs, xs, H, J, L, V)
    rstd = rsqrt_approx_ftz(
        tl.math.div_rn(row_sum(s, 1, L), tl.full([1], D, tl.float32)) + eps
    )
    tl.store(RSTD + row + tl.arange(0, 1), rstd)
    for j in tl.static_range(J):
        col = _split_cols(j, H, J, L, V)
        y = xs[j] * rstd
        if HAS_WEIGHT:
            if W_GROUP > 0 and j % W_GROUP == 0:
                for i in tl.static_range(W_GROUP):
                    w_col = _split_cols(j + i, H, J, L, V)
                    ws = ws + (tl.load(W + w_col, mask=w_col < D, other=0.0),)
            # (weight + gain_center) rounded to the weight's dtype (ATen's
            # add), then cast to x's
            w = ws[j].to(tl.float32) + gain_center
            w = w.to(W.dtype.element_ty).to(X.dtype.element_ty)
            y = y * w.to(tl.float32)
            if not W_APART:
                tl.store(W_EFF + col, w, mask=(col < D) & (row == 0))
        tl.store(OUT + offs + col, y.to(OUT.dtype.element_ty), mask=col < D)
    if HAS_WEIGHT and W_APART:
        if tl.program_id(0) == 0:
            # w for the backward under a register cap: by the first program
            # (not the last one to finish), apart from the loop above, which
            # then doesn't spill
            for j in tl.static_range(J):
                col = _split_cols(j, H, J, L, V)
                w = (
                    tl.load(W + col, mask=col < D, other=0.0).to(tl.float32)
                    + gain_center
                )
                w = w.to(W.dtype.element_ty).to(X.dtype.element_ty)
                tl.store(W_EFF + col, w, mask=col < D)


@triton.jit
def _backward_kernel(
    DY,
    X,
    RSTD,
    DX,
    D: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    J: tl.constexpr,
):
    # Without a weight: grad_x only, one row per program.
    row = tl.program_id(0)
    offs = row.to(tl.int64) * D
    rstd = tl.load(RSTD + row)
    xhs = ()
    dys = ()
    for j in tl.static_range(J):
        col = _split_cols(j, H, J, L, V)
        xh = tl.load(X + offs + col, mask=col < D, other=0.0).to(tl.float32) * rstd
        xhs = xhs + (xh,)
        dys = dys + (tl.load(DY + offs + col, mask=col < D, other=0.0).to(tl.float32),)
    s = _lane_chains(xhs, dys, H, J, L, V)
    mean = tl.math.div_rn(row_sum(s, 1, L), tl.full([1], D, tl.float32))
    for j in tl.static_range(J):
        col = _split_cols(j, H, J, L, V)
        dx = tl.fma(-xhs[j], mean[:, None, None], dys[j]) * rstd
        tl.store(DX + offs + col, dx.to(DX.dtype.element_ty), mask=col < D)


@triton.jit
def _backward_weighted_kernel(
    DY,
    X,
    W_EFF,
    RSTD,
    DX,
    PART,
    T,
    NPROG,
    D: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    J: tl.constexpr,
    IN_REGISTERS: tl.constexpr,
):
    # Program b is native's backward block b: rows b, b + NPROG, ..., each
    # one step of its weight-gradient chain (see the module docstring).
    # IN_REGISTERS: the next row and the weight live in registers; otherwise
    # the next row is prefetched into L2 and the weight read from cache.
    pid = tl.program_id(0)
    accs = ()
    ws = ()
    nxs = ()
    ndys = ()
    for j in tl.static_range(J):
        col = _split_cols(j, H, J, L, V)
        accs = accs + (tl.zeros([H, L, V], tl.float32),)
        if IN_REGISTERS:
            ws = ws + (tl.load(W_EFF + col, mask=col < D, other=0.0),)
            offs = pid.to(tl.int64) * D
            nxs = nxs + (tl.load(X + offs + col, mask=col < D, other=0.0),)
            ndys = ndys + (tl.load(DY + offs + col, mask=col < D, other=0.0),)
    for r in range(pid, T, NPROG):
        offs = r.to(tl.int64) * D
        next_offs = (r + NPROG).to(tl.int64) * D
        rstd = tl.load(RSTD + r)
        xs = nxs
        dys = ndys
        nxs = ()
        ndys = ()
        if not IN_REGISTERS:
            xs = ()
            dys = ()
        for j in tl.static_range(J):
            col = _split_cols(j, H, J, L, V)
            if IN_REGISTERS:
                mask = (col < D) & (r + NPROG < T)
                nxs = nxs + (tl.load(X + next_offs + col, mask=mask, other=0.0),)
                ndys = ndys + (tl.load(DY + next_offs + col, mask=mask, other=0.0),)
            else:
                xs = xs + (tl.load(X + offs + col, mask=col < D, other=0.0),)
                dys = dys + (tl.load(DY + offs + col, mask=col < D, other=0.0),)
        if not IN_REGISTERS:
            if r + NPROG < T:
                for j in tl.static_range(J):
                    # one address per 16-byte vector
                    vec_offs = next_offs + _split_cols(j, H, J, L, 1) * V
                    _prefetch_l2(X + vec_offs)
                    _prefetch_l2(DY + vec_offs)
        # _lane_chains, with x * rstd and dy * w recomputed in each pass
        # (faster than holding them at D = 8192 fp32 on GB300).
        s = tl.zeros([H, L], tl.float32)
        for p in tl.static_range(H):
            if p > 0:
                s = tl.zeros([H, L], tl.float32) + _pick(s, p - 1, H)[None, :]
            for j in tl.static_range(J):
                if IN_REGISTERS:
                    w = ws[j]
                else:
                    col = _split_cols(j, H, J, L, V)
                    w = tl.load(W_EFF + col, mask=col < D, other=0.0)
                xh = xs[j].to(tl.float32) * rstd
                s = fma_chain(xh, dys[j].to(tl.float32) * w.to(tl.float32), s, H, L, V)
        if H > 1:
            s = _pick(s, H - 1, H)[None, :]
        mean = tl.math.div_rn(row_sum(s, 1, L), tl.full([1], D, tl.float32))
        m3 = mean[:, None, None]
        new_accs = ()
        for j in tl.static_range(J):
            col = _split_cols(j, H, J, L, V)
            if IN_REGISTERS:
                w = ws[j]
            else:
                w = tl.load(W_EFF + col, mask=col < D, other=0.0)
            xh = xs[j].to(tl.float32) * rstd
            dy = dys[j].to(tl.float32)
            dx = tl.fma(dy, w.to(tl.float32), -(xh * m3)) * rstd
            tl.store(DX + offs + col, dx.to(DX.dtype.element_ty), mask=col < D)
            # A masked column adds fma(0, 0, acc) == acc (acc stays off -0).
            new_accs = new_accs + (tl.fma(dy, xh, accs[j]),)
        accs = new_accs
    for j in tl.static_range(J):
        col = _split_cols(j, H, J, L, V)
        tl.store(PART + pid.to(tl.int64) * D + col, accs[j], mask=col < D)


def _groups(num_vectors: int) -> int:
    """Groups of warps per row in the input gradient without a weight (launch
    shape only, tuned on GB300 at the models' D): four of a lane's vectors per
    thread where that splits evenly."""
    h = num_vectors // 4
    return h if num_vectors % 4 == 0 and h in (1, 2, 4) else 1


def _rows_per_wave(
    num_vectors: int, lanes: int, per_thread: int, maxnreg: int, sm_count: int
) -> int:
    """Rows (one per program) that run at once on ``sm_count`` SMs with
    ``per_thread`` of a lane's vectors per thread, ``maxnreg`` registers per
    thread (programs per SM: by registers, threads, and at most 32)."""
    threads = num_vectors // per_thread * lanes
    return sm_count * min(_REGISTERS_PER_SM // (threads * maxnreg), 2048 // threads, 32)


def _forward_shape(
    num_vectors: int,
    lanes: int,
    element_size: int,
    has_weight: bool,
    num_rows: int,
    sm_count: int,
):
    """``(groups, maxnreg, reverse, w_group)`` of the forward (launch shape
    only): ``_FORWARD_SHAPES``, or the few-rows or one-wave shape at those
    row counts, where a lane's vectors split evenly, else one group, no
    register cap and the weight read one vector at a time."""
    per_thread, maxnreg, reverse, w_group = _FORWARD_SHAPES[element_size, has_weight]
    rows_per_sm = num_rows / sm_count
    if element_size == 4 and rows_per_sm < _MIN_FP32_ROWS_PER_SM:
        per_thread, maxnreg, reverse, w_group = _FEW_FP32_ROWS_SHAPE
    elif element_size == 2 and has_weight:
        few, many = _BF16_WEIGHTED_ROWS_PER_SM
        if rows_per_sm < few:
            per_thread, maxnreg, reverse, w_group = _FEW_BF16_WEIGHTED_ROWS_SHAPES[0]
        elif rows_per_sm < many:
            per_thread, maxnreg, reverse, w_group = _FEW_BF16_WEIGHTED_ROWS_SHAPES[1]
            one_wave = _ONE_WAVE_BF16_WEIGHTED_SHAPE
            if (
                num_vectors % per_thread == 0
                and num_vectors % one_wave[0] == 0
                and _rows_per_wave(num_vectors, lanes, per_thread, maxnreg, sm_count)
                < num_rows
                <= _rows_per_wave(num_vectors, lanes, *one_wave[:2], sm_count)
            ):
                per_thread, maxnreg, reverse, w_group = one_wave
    h = num_vectors // per_thread
    if num_vectors % per_thread == 0 and h in (1, 2, 4):
        if w_group and (num_vectors // h) % w_group:
            w_group = 1
        return h, maxnreg, reverse, w_group
    return 1, None, reverse, 1


def covers(x_TD, weight_D) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 or fp32 x
    [T, D] with T >= 1, 16-byte aligned (native's RMSNorm takes another path
    otherwise), D a multiple of the 16-byte vector from 4096 bf16 or 2048 fp32
    elements to 32 KiB rows, and no weight or a contiguous bf16 or fp32
    weight [D]."""
    if x_TD.dtype not in (torch.bfloat16, torch.float32) or x_TD.dim() != 2:
        return False
    num_rows, d = x_TD.shape
    row_bytes = d * x_TD.element_size()
    return (
        num_rows >= 1
        and d % vector_width(x_TD.element_size()) == 0
        and row_bytes // backward_lanes(d, x_TD.element_size()) >= _MIN_LANE_BYTES
        and row_bytes <= _MAX_ROW_BYTES
        and x_TD.is_contiguous()
        and x_TD.storage_offset() % vector_width(x_TD.element_size()) == 0
        and (
            weight_D is None
            or (
                weight_D.dtype in (torch.bfloat16, torch.float32)
                and weight_D.shape == (d,)
                and weight_D.is_contiguous()
            )
        )
    )


def forward(x_TD, weight_D, *, gain_center: float, eps: float):
    """``(out_TD, rstd_T)``: ``rms_norm(x, (weight + gain_center).to(x.dtype))``
    and the per-row rstd that ``backward`` takes; with a weight, then the
    effective weight ``w_D`` (x's dtype) that it takes too."""
    t, d = x_TD.shape
    out = torch.empty_like(x_TD)
    rstd = torch.empty(t, device=x_TD.device, dtype=torch.float32)
    w_eff = None if weight_D is None else x_TD.new_empty(d)
    lanes = forward_lanes(d)
    vec = vector_width(x_TD.element_size())
    k = triton.cdiv(d, vec * lanes)
    sm_count = torch.cuda.get_device_properties(x_TD.device).multi_processor_count
    h, maxnreg, reverse, w_group = _forward_shape(
        k, lanes, x_TD.element_size(), weight_D is not None, t, sm_count
    )
    _forward_kernel[(t,)](
        x_TD,
        x_TD if weight_D is None else weight_D,
        out,
        rstd,
        w_eff,
        gain_center,
        eps,
        t,
        D=d,
        V=vec,
        L=lanes,
        H=h,
        J=k // h,
        HAS_WEIGHT=weight_D is not None,
        REVERSE=reverse,
        W_APART=maxnreg is not None,
        W_GROUP=w_group,
        num_warps=max(1, h * lanes // 32),
        maxnreg=maxnreg,
        **_LAUNCH,
    )
    return (out, rstd) if w_eff is None else (out, rstd, w_eff)


def backward(grad_TD, x_TD, rstd_T, weight_D=None, w_eff_D=None):
    """``(grad_x_TD,)``, and ``grad_weight_D`` after it with a weight
    (``weight_D`` for its dtype, ``w_eff_D`` from ``forward``)."""
    t, d = x_TD.shape
    grad_x = torch.empty_like(x_TD)
    lanes = backward_lanes(d, x_TD.element_size())
    vec = vector_width(x_TD.element_size())
    k = triton.cdiv(d, vec * lanes)
    if weight_D is None:
        h = _groups(k)
        _backward_kernel[(t,)](
            grad_TD,
            x_TD,
            rstd_T,
            grad_x,
            D=d,
            V=vec,
            L=lanes,
            H=h,
            J=k // h,
            num_warps=h * lanes // 32,
            **_LAUNCH,
        )
        return (grad_x,)
    sm_count = torch.cuda.get_device_properties(x_TD.device).multi_processor_count
    blocks = weight_grad_programs(t, d, sm_count)
    partial = torch.empty(blocks, d, device=x_TD.device, dtype=torch.float32)
    # Launch shape only, tuned on GB300: two groups of warps per row where a
    # lane's vectors split evenly and the row then fits in registers.
    h = 2 if k % 2 == 0 else 1
    in_registers = k * vec // h <= _MAX_ELEMENTS_IN_REGISTERS
    h = h if in_registers else 1
    _backward_weighted_kernel[(blocks,)](
        grad_TD,
        x_TD,
        w_eff_D,
        rstd_T,
        grad_x,
        partial,
        t,
        blocks,
        D=d,
        V=vec,
        L=lanes,
        H=h,
        J=k // h,
        IN_REGISTERS=in_registers,
        num_warps=h * lanes // 32,
        **_LAUNCH,
    )
    # Native's fused kernel writes the sum in x's dtype; autograd casts it to
    # the weight's.
    grad_w = torch.empty(d, device=x_TD.device, dtype=x_TD.dtype)
    cols, threads = reduce_rows_layout(blocks, d)
    reduce_rows_kernel[(triton.cdiv(d, cols),)](
        partial,
        grad_w,
        blocks,
        d,
        COLS=cols,
        THREADS=threads,
        num_warps=threads // 32,
        **_LAUNCH,
    )
    return grad_x, grad_w.to(weight_D.dtype)
