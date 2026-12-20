# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``flux_adaln_modulate`` that match its native reference
bit for bit on the validated environment below.

Native runs ATen's vectorized LayerNorm (``n = layer_norm(x)``, bf16), then
``a = bf16(1 + scale)``, ``m = bf16(a * n)``, ``out = bf16(m + shift)``. Its
backward runs ATen's LayerNorm input gradient on ``dy = bf16(g * a)``, and
ATen's sums over L of ``g`` (``shift``'s gradient) and of ``bf16(g * n)``
(``scale``'s), each a sum over dim 1 of a contiguous ``[B, L, D]``, which
ATen runs as its sum over dim 0 of an ``[L, B * D]``.

- forward: a row per program, its mean and variance in
  ``kernels/triton/layernorm_order.py``'s order; writes the output and each
  row's mean and rstd, which the custom op saves with the inputs.
- backward: two rows per program: ATen's two row sums, then ``dx``. A second
  kernel visits each image's rows in ``kernels/triton/column_sum_order.py``'s
  order (``column_sum_config(L, B * D)``) and adds ``g`` and ``bf16(g * n)``,
  with ``n`` recomputed from ``x`` and the row's mean and rstd. With one CTA
  per sum (every Flux call site: fewer than 1021 tokens per image) it writes
  the bf16 sums; with several it writes their partials, which
  ``column_sum_order.combine`` adds.

Every op rounds as native's does (no fma contraction beyond the ones ATen's
kernels make; libdevice's rsqrt without flushing denormals).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    store_partials,
    warp_tree,
)
from torchtitan_kernels.kernels.triton.layernorm_order import (
    block_sum,
    grad_chunk,
    input_grad,
    welford_chunk,
    welford_row,
)

EPS = 1e-6
# ATen's threads per row (layernorm_order.threads) for D >= 512.
_THREADS = tl.constexpr(128)
# Launch shapes, tuned on GB300 at 4k to 256k tokens; they don't change the
# bits. The forward takes a row per program, with a warp per 2048 values;
# the input gradient two rows per program.
_FORWARD_VALUES_PER_WARP = 2048
_INPUT_GRAD_LAUNCH = dict(R=2, num_warps=8)
# The sums over L: columns per program, rows of each accumulator per loop
# step, and loop steps in flight (software pipelining stages).
_MODULATION_GRAD_LAUNCH = dict(CB=256, UNROLL=2, STAGES=3, num_warps=4)
# A row's chunks are unrolled; longer rows would spill.
_MAX_D = 8192
# ATen splits a sum whose input's byte offsets don't fit in 32 bits.
_MAX_ELEMENTS = 2**30
# No fma contraction, and libdevice's rsqrt without flushing denormals.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _rows(row0, rows, L, sxb, sxl, R: tl.constexpr):
    # The program's rows: their mask, image, and offset in x.
    row = row0 + tl.arange(0, R)
    rmask = row < rows
    b = row // L
    x_off = b * sxb + (row - b * L) * sxl
    return row, rmask, b, x_off


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    SCALE,
    SHIFT,
    OUT,
    MEAN,
    RSTD,
    rows,
    L,
    sxb,
    sxl,
    ssb,
    shb,
    eps,
    D: tl.constexpr,
    R: tl.constexpr,
):
    row, rmask, b, x_off = _rows(
        tl.program_id(0).to(tl.int64) * R, rows, L, sxb, sxl, R
    )
    col = tl.arange(0, _THREADS)[:, None] * 4 + tl.arange(0, 4)[None, :]
    m = rmask[:, None, None]
    xp = X + x_off[:, None, None] + col[None]
    mean = tl.zeros([R, _THREADS], tl.float32)
    m2 = tl.zeros([R, _THREADS], tl.float32)
    for k in tl.static_range(D // (4 * _THREADS)):
        x = tl.load(xp + k * 4 * _THREADS, mask=m, other=0.0)
        mean, m2 = welford_chunk(x.to(tl.float32), mean, m2, R, k, D)
    mean, m2 = welford_row(mean, m2, R, D)
    rstd = libdevice.rsqrt(tl.math.div_rn(m2, D * 1.0) + eps)
    tl.store(MEAN + row, mean, mask=rmask)
    tl.store(RSTD + row, rstd, mask=rmask)
    mean = mean[:, None, None]
    rstd = rstd[:, None, None]
    sp = SCALE + b[:, None, None] * ssb + col[None]
    hp = SHIFT + b[:, None, None] * shb + col[None]
    op = OUT + row[:, None, None] * D + col[None]
    for k in tl.static_range(D // (4 * _THREADS)):
        c = k * 4 * _THREADS
        x = tl.load(xp + c, mask=m, other=0.0).to(tl.float32)
        n = (rstd * (x - mean)).to(tl.bfloat16).to(tl.float32)
        a = (tl.load(sp + c, mask=m, other=0.0).to(tl.float32) + 1.0).to(tl.bfloat16)
        y = (a.to(tl.float32) * n).to(tl.bfloat16).to(tl.float32)
        y += tl.load(hp + c, mask=m, other=0.0).to(tl.float32)
        tl.store(op + c, y.to(tl.bfloat16), mask=m)


@TritonLauncher
@triton.jit
def _input_grad_kernel(
    G,
    X,
    SCALE,
    MEAN,
    RSTD,
    DX,
    rows,
    L,
    sxb,
    sxl,
    ssb,
    D: tl.constexpr,
    R: tl.constexpr,
):
    # dx of R rows: dy = bf16(g * bf16(1 + scale)), ATen's two row sums, then
    # its input gradient.
    row, rmask, b, x_off = _rows(
        tl.program_id(0).to(tl.int64) * R, rows, L, sxb, sxl, R
    )
    col = tl.arange(0, _THREADS)[:, None] * 4 + tl.arange(0, 4)[None, :]
    m = rmask[:, None, None]
    xp = X + x_off[:, None, None] + col[None]
    gp = G + row[:, None, None] * D + col[None]
    sp = SCALE + b[:, None, None] * ssb + col[None]
    mean = tl.load(MEAN + row, mask=rmask, other=0.0)[:, None]
    rstd = tl.load(RSTD + row, mask=rmask, other=0.0)[:, None]
    s1 = tl.zeros([R, _THREADS], tl.float32)
    s2 = tl.zeros([R, _THREADS], tl.float32)
    for k in tl.static_range(D // (4 * _THREADS)):
        c = k * 4 * _THREADS
        a = (tl.load(sp + c, mask=m, other=0.0).to(tl.float32) + 1.0).to(tl.bfloat16)
        g = tl.load(gp + c, mask=m, other=0.0).to(tl.float32)
        dy = (g * a.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        x = tl.load(xp + c, mask=m, other=0.0).to(tl.float32)
        s1, s2 = grad_chunk(dy, x, mean, rstd, s1, s2, R)
    s1 = block_sum(s1, R)[:, None, None]
    s2 = block_sum(s2, R)[:, None, None]
    mean = mean[:, :, None]
    rstd = rstd[:, :, None]
    dp = DX + row[:, None, None] * D + col[None]
    for k in tl.static_range(D // (4 * _THREADS)):
        c = k * 4 * _THREADS
        a = (tl.load(sp + c, mask=m, other=0.0).to(tl.float32) + 1.0).to(tl.bfloat16)
        g = tl.load(gp + c, mask=m, other=0.0).to(tl.float32)
        dy = (g * a.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        x = tl.load(xp + c, mask=m, other=0.0).to(tl.float32)
        dx = input_grad(dy, D * 1.0, x, mean, rstd, s1, s2, 1.0 / D)
        tl.store(dp + c, dx.to(tl.bfloat16), mask=m)


@TritonLauncher
@triton.jit
def _modulation_grad_kernel(
    G,
    X,
    MEAN,
    RSTD,
    SHIFT_OUT,
    SCALE_OUT,
    L,
    sxb,
    sxl,
    stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    ONE_CTA: tl.constexpr,
    UNROLL: tl.constexpr,
    STAGES: tl.constexpr,
):
    # CTA z of ATen's sums over image b's rows of g (shift's gradient) and
    # bf16(g * n) (scale's), for CB of its columns: warp y adds rows
    # y + z * BH + (4 j + i) * stride into accumulator i. With one CTA,
    # SHIFT_OUT and SCALE_OUT are the bf16 gradients; else each sum's
    # partials (part_strides).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    cmask = cols < D
    first = tl.arange(0, BH) + z * BH
    g0 = tl.zeros([BH, CB], tl.float32)
    g1 = tl.zeros([BH, CB], tl.float32)
    g2 = tl.zeros([BH, CB], tl.float32)
    g3 = tl.zeros([BH, CB], tl.float32)
    p0 = tl.zeros([BH, CB], tl.float32)
    p1 = tl.zeros([BH, CB], tl.float32)
    p2 = tl.zeros([BH, CB], tl.float32)
    p3 = tl.zeros([BH, CB], tl.float32)
    for j0 in tl.range(0, tl.cdiv(L, 4 * stride * UNROLL), num_stages=STAGES):
        for ji in tl.static_range(4 * UNROLL):
            i = ji % 4
            r = first + (4 * j0 * UNROLL + ji) * stride
            rm = r < L
            mm = rm[:, None] & cmask[None, :]
            row = b * L + r
            g = tl.load(G + row[:, None] * D + cols[None, :], mask=mm, other=0.0)
            x = tl.load(
                X + b * sxb + r[:, None].to(tl.int64) * sxl + cols[None, :],
                mask=mm,
                other=0.0,
            )
            mean = tl.load(MEAN + row, mask=rm, other=0.0)[:, None]
            rstd = tl.load(RSTD + row, mask=rm, other=0.0)[:, None]
            n = (rstd * (x.to(tl.float32) - mean)).to(tl.bfloat16).to(tl.float32)
            g = g.to(tl.float32)
            gn = (g * n).to(tl.bfloat16).to(tl.float32)
            # masked rows load 0: +0 leaves an accumulator unchanged
            if i == 0:
                g0 += g
                p0 += gn
            elif i == 1:
                g1 += g
                p1 += gn
            elif i == 2:
                g2 += g
                p2 += gn
            else:
                g3 += g
                p3 += gn
    if ONE_CTA:
        shift = warp_tree(((g0 + g1) + g2) + g3, BH, CB)
        scale = warp_tree(((p0 + p1) + p2) + p3, BH, CB)
        tl.store(SHIFT_OUT + b * D + cols, shift.to(tl.bfloat16), mask=cmask)
        tl.store(SCALE_OUT + b * D + cols, scale.to(tl.bfloat16), mask=cmask)
    else:
        off = b * D * part_strides[1]
        store_partials(
            SHIFT_OUT + off, g0, g1, g2, g3, z, cols, cmask, part_strides, BH, CB
        )
        store_partials(
            SCALE_OUT + off, p0, p1, p2, p3, z, cols, cmask, part_strides, BH, CB
        )


def covers(x_BLD, scale_B1D, shift_B1D) -> bool:
    """Whether these kernels take the inputs: bf16 ``x_BLD`` ``[B, L, D]``
    and ``scale_B1D``, ``shift_B1D`` ``[B, 1, D]``, each with unit stride
    along D, D a multiple of 512 up to 8192 (whole chunks of a row),
    ``x_BLD`` 8-byte aligned in its storage if contiguous (ATen's vectorized
    LayerNorm), and at most 2^30 elements (ATen's sums over L without 32-bit
    splits)."""
    if x_BLD.dim() != 3 or 0 in x_BLD.shape:
        return False
    B, L, D = x_BLD.shape
    return (
        all(t.dtype == torch.bfloat16 for t in (x_BLD, scale_B1D, shift_B1D))
        and scale_B1D.shape == shift_B1D.shape == (B, 1, D)
        and all(t.stride(-1) == 1 for t in (x_BLD, scale_B1D, shift_B1D))
        and D % 512 == 0
        and D <= _MAX_D
        and (not x_BLD.is_contiguous() or x_BLD.storage_offset() % 4 == 0)
        and B * L * D <= _MAX_ELEMENTS
    )


def forward(x_BLD, scale_B1D, shift_B1D):
    """``(out_BLD, mean, rstd)``: the output, and each row's fp32 mean and
    rstd (``B * L``)."""
    B, L, D = x_BLD.shape
    rows = B * L
    out = torch.empty(B, L, D, device=x_BLD.device, dtype=x_BLD.dtype)
    mean = torch.empty(rows, device=x_BLD.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    _forward_kernel[(rows,)](
        x_BLD,
        scale_B1D,
        shift_B1D,
        out,
        mean,
        rstd,
        rows,
        L,
        x_BLD.stride(0),
        x_BLD.stride(1),
        scale_B1D.stride(0),
        shift_B1D.stride(0),
        EPS,
        D=D,
        R=1,
        num_warps=next_power_of_2(cdiv(D, _FORWARD_VALUES_PER_WARP)),
        **_OPTIONS,
    )
    return out, mean, rstd


def backward(grad_BLD, x_BLD, scale_B1D, mean, rstd):
    """``(grad_x_BLD, grad_scale_B1D, grad_shift_B1D)`` from the contiguous
    output gradient."""
    B, L, D = x_BLD.shape
    rows = B * L
    dev = x_BLD.device
    grad_x = torch.empty(B, L, D, device=dev, dtype=x_BLD.dtype)
    _input_grad_kernel[(cdiv(rows, _INPUT_GRAD_LAUNCH["R"]),)](
        grad_BLD,
        x_BLD,
        scale_B1D,
        mean,
        rstd,
        grad_x,
        rows,
        L,
        x_BLD.stride(0),
        x_BLD.stride(1),
        scale_B1D.stride(0),
        D=D,
        **_INPUT_GRAD_LAUNCH,
        **_OPTIONS,
    )
    height, ctas, stride = column_sum_config(L, B * D, dev)
    grad_shift = torch.empty(B, 1, D, device=dev, dtype=x_BLD.dtype)
    grad_scale = torch.empty_like(grad_shift)
    if ctas == 1:
        outs, part_strides = (grad_shift, grad_scale), grad_shift.stride()
    else:
        part = partials(2, B * D, height, ctas, dev)
        outs, part_strides = (part[0], part[1]), part.stride()
    cb = _MODULATION_GRAD_LAUNCH["CB"]
    _modulation_grad_kernel[(cdiv(D, cb), ctas, B)](
        grad_BLD,
        x_BLD,
        mean,
        rstd,
        *outs,
        L,
        x_BLD.stride(0),
        x_BLD.stride(1),
        stride,
        part_strides,
        D=D,
        BH=height,
        ONE_CTA=ctas == 1,
        **_MODULATION_GRAD_LAUNCH,
        **_OPTIONS,
    )
    if ctas > 1:
        for i, grad in enumerate((grad_shift, grad_scale)):
            combine(part[i : i + 1], grad.view(1, B * D), ctas, accumulate=False)
    return grad_x, grad_scale, grad_shift
