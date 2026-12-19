# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``layer_norm`` that match its native reference,
``F.layer_norm``, bit for bit on the validated environment below.

Native runs ATen's vectorized LayerNorm kernels: the forward and the input
gradient in ``kernels/triton/layernorm_order.py``'s order, and the weight and
bias gradients in ``GammaBetaBackwardCUDAKernelTemplate``'s:

- each of its threads takes a column and adds, from +0, ``fma(g * (x -
  mean), rstd, s)`` and ``s + g`` over its rows in order: thread y of a
  ``[32, Y]`` block takes rows ``m + 8 y + i`` (``i < 8``) for ``m = 0, 8 Y,
  16 Y, ..``, with ``Y`` 1, 8, 16 or 32 as the rows number fewer than 64,
  128, 256 or more, and the Y sums add by a halving tree, rounded once;
- with more than 65536 rows and ``D / 32 < SMs / 2`` (integer divisions),
  ``P = min(32768 / ceil(D / 32), ceil(rows / 32))`` CTAs each add rows
  ``32 b + i + 32 P j`` (``i < 32``) into fp32
  partials, and its sum over dim 0 (``column_sum_order``) of the ``[P, D]``
  partials gives the gradient, cast to the parameter dtype.

These kernels:

- forward: ``R`` rows per program; writes the output and each row's mean
  and rstd, which the custom op saves with the inputs.
- input gradient: ``R`` rows per program; in the partials case, program b
  is CTA b, takes its rows one at a time in order and also adds its
  partials.
- weight and bias gradients with one CTA: a program per block of columns
  and thread y, pipelined, then the halving tree in a small kernel; with
  partials, their sum over dim 0 in ATen's order.

Every op rounds as native's does (no fma contraction besides ATen's own,
libdevice's rsqrt without flushing denormals).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton import layernorm_order
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    store_partials,
    warp_tree,
)
from torchtitan_kernels.kernels.triton.layernorm_order import (
    block_sum,
    CHUNK,
    grad_chunk,
    input_grad,
    welford_chunk,
    welford_last_chunk,
    welford_row,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import split8

# A row's chunks are unrolled; longer rows would spill.
_MAX_D = 8192
# ATen's weight-gradient partials: from this many rows, with few column
# blocks of 32 (fewer than half the SMs), at most this many CTAs.
_HUGE_ROWS = 64 * 1024
_MAX_PARTIAL_CTAS = 64 * 1024 // 2
# No fma contraction, and libdevice's rsqrt without flushing denormals.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _rows(row0, rows, S1, sx0, sx1, R: tl.constexpr):
    # The program's rows: their mask and offset in x ([rows / S1, S1, D]).
    row = row0 + tl.arange(0, R)
    rmask = row < rows
    lead = row // S1
    return row, rmask, lead * sx0 + (row - lead * S1) * sx1


@triton.jit
def _chunk(k: tl.constexpr, D: tl.constexpr, T: tl.constexpr, TL: tl.constexpr):
    # Chunk k's columns ([1, T, 4], or [1, TL, 4] for the partial last one)
    # and their mask.
    if k < D // CHUNK:
        col = k * CHUNK + tl.arange(0, T)[:, None] * 4 + tl.arange(0, 4)[None, :]
        return col[None], (col < D)[None]
    else:
        col = k * CHUNK + tl.arange(0, TL)[:, None] * 4 + tl.arange(0, 4)[None, :]
        return col[None], (col < D)[None]


@triton.jit
def _forward_kernel(
    X,
    W,
    B,
    OUT,
    MEAN,
    RSTD,
    rows,
    S1,
    sx0,
    sx1,
    eps,
    D: tl.constexpr,
    T: tl.constexpr,
    TL: tl.constexpr,
    R: tl.constexpr,
    AFFINE: tl.constexpr,
):
    # A row is D // 512 whole chunks [R, T, 4], then its partial last chunk
    # on the TL threads that can hold some of it (TL = 0 for none).
    row, rmask, x_off = _rows(tl.program_id(0).to(tl.int64) * R, rows, S1, sx0, sx1, R)
    m = rmask[:, None, None]
    xp = X + x_off[:, None, None]
    mean = tl.zeros([R, T], tl.float32)
    m2 = tl.zeros([R, T], tl.float32)
    for k in tl.static_range(D // CHUNK + (TL > 0)):
        c, cm = _chunk(k, D, T, TL)
        x = tl.load(xp + c, mask=m & cm, other=0.0).to(tl.float32)
        if k < D // CHUNK:
            mean, m2 = welford_chunk(x, mean, m2, R, k, D)
        else:
            mean, m2 = welford_last_chunk(x, mean, m2, R, D)
    mean, m2 = welford_row(mean, m2, R, D)
    rstd = libdevice.rsqrt(tl.math.div_rn(m2, D * 1.0) + eps)
    tl.store(MEAN + row, mean, mask=rmask)
    tl.store(RSTD + row, rstd, mask=rmask)
    mean = mean[:, None, None]
    rstd = rstd[:, None, None]
    op = OUT + row[:, None, None] * D
    for k in tl.static_range(D // CHUNK + (TL > 0)):
        c, cm = _chunk(k, D, T, TL)
        y = rstd * (tl.load(xp + c, mask=m & cm, other=0.0).to(tl.float32) - mean)
        if AFFINE:
            w = tl.load(W + c, mask=cm, other=0.0).to(tl.float32)
            b = tl.load(B + c, mask=cm, other=0.0).to(tl.float32)
            y = tl.fma(w, y, b)
        tl.store(op + c, y.to(OUT.dtype.element_ty), mask=m & cm)


@triton.jit
def _input_grad_kernel(
    G,
    X,
    W,
    MEAN,
    RSTD,
    DX,
    SW,
    SB,
    rows,
    S1,
    sx0,
    sx1,
    D: tl.constexpr,
    T: tl.constexpr,
    R: tl.constexpr,
    AFFINE: tl.constexpr,
    PARTIALS: tl.constexpr,
    STAGES: tl.constexpr,
):
    # R rows per program; with PARTIALS (R = 1), program p is ATen's
    # weight-gradient CTA p of P and also adds rows 32 p + i + 32 P j (i <
    # 32) in order into row p of the [P, D] fp32 partials SW and SB.
    col = tl.arange(0, T)[:, None] * 4 + tl.arange(0, 4)[None, :]
    if PARTIALS:
        p = tl.program_id(0)
        steps = 32 * tl.cdiv(rows - 32 * p, 32 * tl.num_programs(0))
    else:
        steps = 1
    w0 = tl.zeros([1, T, 4], tl.float32)
    w1 = tl.zeros([1, T, 4], tl.float32)
    w2 = tl.zeros([1, T, 4], tl.float32)
    w3 = tl.zeros([1, T, 4], tl.float32)
    w4 = tl.zeros([1, T, 4], tl.float32)
    b0 = tl.zeros([1, T, 4], tl.float32)
    b1 = tl.zeros([1, T, 4], tl.float32)
    b2 = tl.zeros([1, T, 4], tl.float32)
    b3 = tl.zeros([1, T, 4], tl.float32)
    b4 = tl.zeros([1, T, 4], tl.float32)
    for step in tl.range(steps, num_stages=STAGES):
        if PARTIALS:
            row0 = 32 * p + 32 * tl.num_programs(0) * (step // 32) + step % 32
        else:
            row0 = tl.program_id(0) * R
        row, rmask, x_off = _rows(row0.to(tl.int64), rows, S1, sx0, sx1, R)
        xp = X + x_off[:, None, None] + col[None]
        gp = G + row[:, None, None] * D + col[None]
        mean = tl.load(MEAN + row, mask=rmask, other=0.0)[:, None]
        rstd = tl.load(RSTD + row, mask=rmask, other=0.0)[:, None]
        s1 = tl.zeros([R, T], tl.float32)
        s2 = tl.zeros([R, T], tl.float32)
        for k in tl.static_range((D + CHUNK - 1) // CHUNK):
            c = k * CHUNK
            cm = (c + col < D)[None]
            m = rmask[:, None, None] & cm
            dy = tl.load(gp + c, mask=m, other=0.0).to(tl.float32)
            if AFFINE:
                dy = dy * tl.load(W + c + col[None], mask=cm, other=0.0).to(tl.float32)
            x = tl.load(xp + c, mask=m, other=0.0).to(tl.float32)
            s1, s2 = grad_chunk(dy, x, mean, rstd, s1, s2, R)
        s1 = block_sum(s1, R)[:, None, None]
        s2 = block_sum(s2, R)[:, None, None]
        mean = mean[:, :, None]
        rstd = rstd[:, :, None]
        dp = DX + row[:, None, None] * D + col[None]
        for k in tl.static_range((D + CHUNK - 1) // CHUNK):
            c = k * CHUNK
            cm = (c + col < D)[None]
            m = rmask[:, None, None] & cm
            n_w = D * 1.0
            if AFFINE:
                n_w = n_w * tl.load(W + c + col[None], mask=cm, other=0.0).to(
                    tl.float32
                )
            dy = tl.load(gp + c, mask=m, other=0.0).to(tl.float32)
            x = tl.load(xp + c, mask=m, other=0.0).to(tl.float32)
            dx = input_grad(dy, n_w, x, mean, rstd, s1, s2, 1.0 / D)
            tl.store(dp + c, dx.to(DX.dtype.element_ty), mask=m)
            if PARTIALS:
                # a masked row loads 0: +0 leaves a sum unchanged
                if k == 0:
                    w0 = tl.fma(dy * (x - mean), rstd, w0)
                    b0 = b0 + dy
                elif k == 1:
                    w1 = tl.fma(dy * (x - mean), rstd, w1)
                    b1 = b1 + dy
                elif k == 2:
                    w2 = tl.fma(dy * (x - mean), rstd, w2)
                    b2 = b2 + dy
                elif k == 3:
                    w3 = tl.fma(dy * (x - mean), rstd, w3)
                    b3 = b3 + dy
                else:
                    w4 = tl.fma(dy * (x - mean), rstd, w4)
                    b4 = b4 + dy
    if PARTIALS:
        out = p.to(tl.int64) * D + col[None]
        for k in tl.static_range((D + CHUNK - 1) // CHUNK):
            cm = (k * CHUNK + col < D)[None]
            if k == 0:
                tl.store(SW + out, w0, mask=cm)
                tl.store(SB + out, b0, mask=cm)
            elif k == 1:
                tl.store(SW + out + CHUNK, w1, mask=cm)
                tl.store(SB + out + CHUNK, b1, mask=cm)
            elif k == 2:
                tl.store(SW + out + 2 * CHUNK, w2, mask=cm)
                tl.store(SB + out + 2 * CHUNK, b2, mask=cm)
            elif k == 3:
                tl.store(SW + out + 3 * CHUNK, w3, mask=cm)
                tl.store(SB + out + 3 * CHUNK, b3, mask=cm)
            else:
                tl.store(SW + out + 4 * CHUNK, w4, mask=cm)
                tl.store(SB + out + 4 * CHUNK, b4, mask=cm)


@triton.jit
def _weight_grad_kernel(
    G,
    X,
    MEAN,
    RSTD,
    SW,
    SB,
    rows,
    S1,
    sx0,
    sx1,
    D: tl.constexpr,
    CB: tl.constexpr,
    STAGES: tl.constexpr,
):
    # ATen's weight and bias gradients with one CTA: its thread y of BY adds
    # rows m + 8 y + i, i < 8, for m = 0, 8 BY, 16 BY, .., in order. Program
    # (cb, y) is that thread for columns cb * CB .. (BY = num_programs(1))
    # and writes its sums to row y of the [BY, D] fp32 SW and SB, which
    # _thread_tree_kernel adds.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols[None, :] < D
    p = tl.program_id(1)
    dw = tl.zeros([1, CB], tl.float32)
    db = tl.zeros([1, CB], tl.float32)
    rel = tl.arange(0, 8)[:, None]
    for m0 in tl.range(p * 8, rows, 8 * tl.num_programs(1), num_stages=STAGES):
        row = (m0 + rel).to(tl.int64)
        rm = row < rows
        lead = row // S1
        x_off = lead * sx0 + (row - lead * S1) * sx1
        g = tl.load(G + row * D + cols[None, :], mask=rm & cmask, other=0.0)
        x = tl.load(X + x_off + cols[None, :], mask=rm & cmask, other=0.0)
        mean = tl.load(MEAN + row, mask=rm, other=0.0)
        rstd = tl.broadcast_to(tl.load(RSTD + row, mask=rm, other=0.0), [8, CB])
        g = g.to(tl.float32)
        t = g * (x.to(tl.float32) - mean)
        # [8, CB] -> the 8 rows, in order
        g0, g1, g2, g3, g4, g5, g6, g7 = split8(tl.trans(g)[None], 1, CB)
        t0, t1, t2, t3, t4, t5, t6, t7 = split8(tl.trans(t)[None], 1, CB)
        r0, r1, r2, r3, r4, r5, r6, r7 = split8(tl.trans(rstd)[None], 1, CB)
        # masked rows load 0: +0 leaves a sum unchanged
        dw = tl.fma(t0, r0, dw)
        db = db + g0
        dw = tl.fma(t1, r1, dw)
        db = db + g1
        dw = tl.fma(t2, r2, dw)
        db = db + g2
        dw = tl.fma(t3, r3, dw)
        db = db + g3
        dw = tl.fma(t4, r4, dw)
        db = db + g4
        dw = tl.fma(t5, r5, dw)
        db = db + g5
        dw = tl.fma(t6, r6, dw)
        db = db + g6
        dw = tl.fma(t7, r7, dw)
        db = db + g7
    out = p.to(tl.int64) * D + cols[None, :]
    tl.store(SW + out, dw, mask=cmask)
    tl.store(SB + out, db, mask=cmask)


@triton.jit
def _thread_tree_kernel(
    SW, SB, DW, DB, D: tl.constexpr, BY: tl.constexpr, CB: tl.constexpr
):
    # ATen's halving tree over its BY threads' sums ([BY, D] fp32), rounded
    # once into the gradients.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    off = tl.arange(0, BY)[:, None] * D + cols[None, :]
    m = cols[None, :] < D
    dw = warp_tree(tl.load(SW + off, mask=m, other=0.0), BY, CB)
    db = warp_tree(tl.load(SB + off, mask=m, other=0.0), BY, CB)
    tl.store(DW + cols, dw.to(DW.dtype.element_ty), mask=cols < D)
    tl.store(DB + cols, db.to(DB.dtype.element_ty), mask=cols < D)


@triton.jit
def _cta_sum_kernel(
    SW,
    SB,
    OUT_W,
    OUT_B,
    P,
    stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    ONE_CTA: tl.constexpr,
    STAGES: tl.constexpr,
):
    # ATen's sum over dim 0 of the [P, D] fp32 CTA partials SW and SB, CTA
    # z = program_id(1) of it for columns cb * CB ..: warp y adds rows y + z
    # * BH + (4 j + i) * stride into accumulator i (column_sum_order). With
    # one CTA, OUT_W and OUT_B are the gradients; else each sum's partials
    # (part_strides).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    first = tl.arange(0, BH) + z * BH
    w0 = tl.zeros([BH, CB], tl.float32)
    w1 = tl.zeros([BH, CB], tl.float32)
    w2 = tl.zeros([BH, CB], tl.float32)
    w3 = tl.zeros([BH, CB], tl.float32)
    b0 = tl.zeros([BH, CB], tl.float32)
    b1 = tl.zeros([BH, CB], tl.float32)
    b2 = tl.zeros([BH, CB], tl.float32)
    b3 = tl.zeros([BH, CB], tl.float32)
    for j in tl.range(0, tl.cdiv(P, 4 * stride), num_stages=STAGES):
        for i in tl.static_range(4):
            r = (first + (4 * j + i) * stride).to(tl.int64)
            m = (r < P)[:, None] & cmask[None, :]
            off = r[:, None] * D + cols[None, :]
            # masked rows load 0: +0 leaves an accumulator unchanged
            w = tl.load(SW + off, mask=m, other=0.0)
            b = tl.load(SB + off, mask=m, other=0.0)
            if i == 0:
                w0 += w
                b0 += b
            elif i == 1:
                w1 += w
                b1 += b
            elif i == 2:
                w2 += w
                b2 += b
            else:
                w3 += w
                b3 += b
    if ONE_CTA:
        w = warp_tree(((w0 + w1) + w2) + w3, BH, CB)
        b = warp_tree(((b0 + b1) + b2) + b3, BH, CB)
        tl.store(OUT_W + cols, w.to(OUT_W.dtype.element_ty), mask=cmask)
        tl.store(OUT_B + cols, b.to(OUT_B.dtype.element_ty), mask=cmask)
    else:
        store_partials(OUT_W, w0, w1, w2, w3, z, cols, cmask, part_strides, BH, CB)
        store_partials(OUT_B, b0, b1, b2, b3, z, cols, cmask, part_strides, BH, CB)


def _aligned(t: torch.Tensor) -> bool:
    # 8-byte aligned in its storage, as ATen's vectorized kernels need.
    return t.storage_offset() * t.element_size() % 8 == 0


def covers(x, weight, bias, normalized_shape) -> bool:
    """Whether these kernels take the inputs: bf16 ``x`` ``[..., D]`` (2-D or
    3-D, unit stride along D, aligned if contiguous), ``normalized_shape ==
    (D,)`` with D a multiple of 4 up to 8192, and bf16 contiguous aligned
    ``weight`` and ``bias`` ``[D]``, or both None: ATen's vectorized
    LayerNorm."""
    if x.dim() not in (2, 3) or x.numel() == 0:
        return False
    D = x.shape[-1]
    if (weight is None) != (bias is None):
        return False
    params = () if weight is None else (weight, bias)
    return (
        x.dtype == torch.bfloat16
        and tuple(normalized_shape) == (D,)
        and layernorm_order.covers(D)
        and D <= _MAX_D
        and x.stride(-1) == 1
        and (not x.is_contiguous() or _aligned(x))
        and all(
            p.dtype == torch.bfloat16
            and p.shape == (D,)
            and p.is_contiguous()
            and _aligned(p)
            for p in params
        )
    )


def _row_layout(x: torch.Tensor) -> tuple[int, int, int]:
    # (S1, sx0, sx1): row r of x is at (r // S1) * sx0 + (r % S1) * sx1; S1
    # is 1 (no division) when the rows are evenly spaced.
    if x.dim() == 2:
        return 1, x.stride(0), 0
    if x.stride(0) == x.shape[1] * x.stride(1):
        return 1, x.stride(1), 0
    return x.shape[1], x.stride(0), x.stride(1)


def _row_launch(D: int, *, forward: bool) -> dict:
    # Rows and warps per program of the row kernels, tuned on GB300 at 4k
    # to 256k rows; they don't change the bits.
    if forward:
        if D <= 256:
            return dict(R=4, num_warps=1)
        if D <= 2048:
            return dict(R=2, num_warps=1)
        return dict(R=1, num_warps=2 if D <= 4096 else 4)
    if D <= 128:
        return dict(R=4, num_warps=1)
    if D <= 512:
        return dict(R=2, num_warps=1)
    return dict(R=1, num_warps=2 if D <= 2048 else 4)


def forward(x, weight, bias, *, eps: float):
    """``(out, mean, rstd)``: the output, and each row's fp32 mean and
    rstd."""
    D = x.shape[-1]
    rows = x.numel() // D
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    mean = torch.empty(rows, device=x.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    launch = _row_launch(D, forward=True)
    _forward_kernel[(triton.cdiv(rows, launch["R"]),)](
        x,
        weight,
        bias,
        out,
        mean,
        rstd,
        rows,
        *_row_layout(x),
        eps,
        D=D,
        T=layernorm_order.threads(D),
        TL=layernorm_order.last_threads(D),
        AFFINE=weight is not None,
        **launch,
        **_OPTIONS,
    )
    return out, mean, rstd


def backward(grad, x, weight, mean, rstd):
    """``(grad_x,)``, with a weight ``(grad_x, grad_weight, grad_bias)``,
    from the contiguous output gradient."""
    D = x.shape[-1]
    rows = x.numel() // D
    dev = x.device
    grad_x = torch.empty(x.shape, device=dev, dtype=x.dtype)
    layout = _row_layout(x)
    launch = _row_launch(D, forward=False)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    # ATen's weight and bias gradients are its CTAs' partials from this many
    # rows with few column blocks, else one CTA's threads.
    huge = weight is not None and rows > _HUGE_ROWS and D // 32 < sm_count // 2
    if huge:
        programs = min(_MAX_PARTIAL_CTAS // triton.cdiv(D, 32), triton.cdiv(rows, 32))
        # The input gradient's programs are the CTAs, adding their partials
        # (up to 5 chunks a row: D < 2432 with 152 SMs).
        assert D <= 5 * CHUNK.value
        # Tuned on GB300.
        launch = dict(R=1, num_warps=1 if D <= 1024 else 2, STAGES=4 if D <= 256 else 3)
        grid = (programs,)
    else:
        programs = 1 if rows < 64 else 8 if rows < 128 else 16 if rows < 256 else 32
        grid = (triton.cdiv(rows, launch["R"]),)
        launch = dict(launch, STAGES=1)
    if weight is not None:
        sums_w = torch.empty(programs, D, device=dev, dtype=torch.float32)
        sums_b = torch.empty_like(sums_w)
    else:
        sums_w = sums_b = None
    _input_grad_kernel[grid](
        grad,
        x,
        weight,
        mean,
        rstd,
        grad_x,
        sums_w,
        sums_b,
        rows,
        *layout,
        D=D,
        T=layernorm_order.threads(D),
        AFFINE=weight is not None,
        PARTIALS=huge,
        **launch,
        **_OPTIONS,
    )
    if weight is None:
        return (grad_x,)
    grad_w = torch.empty_like(weight)
    grad_b = torch.empty_like(weight)
    if huge:
        # ATen sums its CTAs' partials with its sum over dim 0, then casts.
        height, ctas, stride = column_sum_config(programs, D, dev)
        cb = max(4, 128 // height)
        one = ctas == 1
        out_w = grad_w if one else partials(1, D, height, ctas, dev)
        out_b = grad_b if one else partials(1, D, height, ctas, dev)
        _cta_sum_kernel[(triton.cdiv(D, cb), ctas)](
            sums_w,
            sums_b,
            out_w,
            out_b,
            programs,
            stride,
            out_w.stride() if not one else (0, 0, 0, 0),
            D=D,
            BH=height,
            CB=cb,
            ONE_CTA=one,
            STAGES=3,
            num_warps=max(1, height * cb // 128),
            **_OPTIONS,
        )
        if not one:
            combine(out_w, grad_w.view(1, D), ctas, accumulate=False)
            combine(out_b, grad_b.view(1, D), ctas, accumulate=False)
        return grad_x, grad_w, grad_b
    # One program per column block and thread of ATen's CTA; tuned on GB300.
    cb = 32 if D <= 256 else 64
    _weight_grad_kernel[(triton.cdiv(D, cb), programs)](
        grad,
        x,
        mean,
        rstd,
        sums_w,
        sums_b,
        rows,
        *layout,
        D=D,
        CB=cb,
        STAGES=12,
        num_warps=1,
        **_OPTIONS,
    )
    _thread_tree_kernel[(triton.cdiv(D, 64),)](
        sums_w, sums_b, grad_w, grad_b, D=D, BY=programs, CB=64, **_OPTIONS
    )
    return grad_x, grad_w, grad_b
