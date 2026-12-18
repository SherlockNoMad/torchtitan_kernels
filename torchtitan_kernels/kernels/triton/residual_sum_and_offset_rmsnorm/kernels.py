# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``residual_sum_and_offset_rmsnorm`` that match its
native reference bit for bit on the validated environment below.

Native computes ``h = residual + delta`` (bf16), then in fp32
``x = h.float()``, ``variance = x.pow(2).mean(-1)``, ``x * rsqrt(variance +
eps)`` and ``(1 + weight.float()) * x_normed``, cast to bf16. Its two
reductions over D (the mean square, and the backward's sum for the rsqrt)
are ATen's row reductions (``kernels/triton/row_sum_order.py``); the weight
gradient sums the fp32 product ``grad.float() * x_normed`` over T in ATen's
column order (``kernels/triton/column_sum_order.py``) and casts it to bf16.
These kernels hold each row in registers and reread the reductions' chunks
from cache in ATen's order:

- forward: one pass per row; writes ``h``, ``rstd`` (saved) and the output.
- backward: one pass per row; the rsqrt's gradient, then the input gradient.
  With many rows (an accumulator program per SM or more, with 4 rows each or
  more) the pass visits them in the column sum's order, one program per
  accumulator of ATen's (CTA z, warp y, accumulator i), and keeps its running
  sum of the weight's product over its rows; a small kernel reduces each
  CTA's accumulators, and the column-sum module's ``combine`` adds the CTAs.
  Otherwise each program takes one row, and a second kernel recomputes the
  products in the column sum's order.

Every op rounds as native's does (no fma contraction; libdevice's rsqrt,
compiled without flushing denormals, ``enable_reflect_ftz=False``):

- forward: ``rstd = rsqrt(sum(x * x) * mean_factor + eps)``,
  ``out = bf16((1 + w) * (x * rstd))``;
- backward: ``s = sum((g * (1 + w)) * x)``,
  ``coef = ((s * -0.5) * ((rstd * rstd) * rstd)) * fl(1 / D)``,
  ``grad_in = bf16(grad_h + bf16((g * (1 + w)) * rstd + coef * (x * 2)))``,
  and the weight's product ``g * (x * rstd)``.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree

# Launch shapes, tuned on GB300; they don't change the bits.
# A row's values per warp, by ATen's lanes per row (warps: a power of 2).
_ROW_VALUES_PER_WARP = {32: 1024, 512: 2048}
_CHUNK_UNROLL = 4  # reduction chunks in flight
_COLUMNS = 128  # columns per program of the weight gradient's other kernels
# The one-pass backward takes at least one accumulator program per SM, each
# with this many rows; with fewer, the two-pass backward is faster.
_MIN_ROWS_PER_ACCUMULATOR = 4
# No fma contraction, and libdevice's rsqrt without flushing denormals: with
# eps = 0, a row below about 1e-19 has a denormal mean, whose rsqrt native
# keeps finite.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _load_f32(PTR, offs, mask):
    return tl.load(PTR + offs, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _forward_kernel(
    RES,
    DELTA,
    W,
    H,
    OUT,
    RSTD,
    mean_factor,
    eps,
    D: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    LANES: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Row r, held as two power-of-2 pieces [0, P0) and [P0, P0 + P1).
    r = tl.program_id(0).to(tl.int64)
    base = r * D
    c_0 = tl.arange(0, P0)
    c_1 = P0 + tl.arange(0, P1)
    m_0 = c_0 < D
    m_1 = c_1 < D
    h_0 = (_load_f32(RES, base + c_0, m_0) + _load_f32(DELTA, base + c_0, m_0)).to(
        tl.bfloat16
    )
    h_1 = (_load_f32(RES, base + c_1, m_1) + _load_f32(DELTA, base + c_1, m_1)).to(
        tl.bfloat16
    )
    tl.store(H + base + c_0, h_0, mask=m_0)
    tl.store(H + base + c_1, h_1, mask=m_1)
    # The mean square in ATen's row order, its chunks reread from cache.
    R: tl.constexpr = 4 * LANES
    lc = tl.arange(0, R)[None, :]
    acc = tl.zeros([1, R], tl.float32)
    for c0 in tl.range(0, D, R, loop_unroll_factor=UNROLL):
        m = c0 + lc < D
        x = (
            (_load_f32(RES, base + c0 + lc, m) + _load_f32(DELTA, base + c0 + lc, m))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        acc += x * x
    variance = lane_tree(lane_chain(acc, 1, LANES, 4), 1, LANES) * mean_factor
    rstd = libdevice.rsqrt(variance + eps)
    tl.store(RSTD + r + tl.arange(0, 1), rstd)
    out_0 = (1.0 + _load_f32(W, c_0, m_0)) * (h_0.to(tl.float32) * rstd)
    out_1 = (1.0 + _load_f32(W, c_1, m_1)) * (h_1.to(tl.float32) * rstd)
    tl.store(OUT + base + c_0, out_0.to(tl.bfloat16), mask=m_0)
    tl.store(OUT + base + c_1, out_1.to(tl.bfloat16), mask=m_1)


@triton.jit
def _input_grad(GRAD_IN, offs, mask, g, x, grad_h, scale, rstd, coef):
    grad_x = ((g * scale) * rstd + coef * (x * 2.0)).to(tl.bfloat16)
    grad_in = grad_h.to(tl.float32) + grad_x.to(tl.float32)
    tl.store(GRAD_IN + offs, grad_in.to(tl.bfloat16), mask=mask)


@triton.jit
def _backward_kernel(
    GRAD_OUT,
    GRAD_H,
    H,
    W,
    RSTD,
    GRAD_IN,
    ACC,
    T,
    stride,
    D: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    LANES: tl.constexpr,
    BH: tl.constexpr,
    UNROLL: tl.constexpr,
    WEIGHT: tl.constexpr,
):
    # With WEIGHT, program p is accumulator i of warp y of CTA z in ATen's
    # column sum: it visits rows y + z * BH + (4 j + i) * stride in order and
    # adds each row's weight product into ACC[p] ([ctas, BH, 4, D]).
    # Otherwise program p takes row p alone. A row is held as two power-of-2
    # pieces [0, P0) and [P0, P0 + P1).
    p = tl.program_id(0)
    if WEIGHT:
        first = p % (4 * BH) // 4 + p // (4 * BH) * BH + p % 4 * stride
        step = 4 * stride
    else:
        first = p
        step = T
    c_0 = tl.arange(0, P0)
    c_1 = P0 + tl.arange(0, P1)
    m_0 = c_0 < D
    m_1 = c_1 < D
    R: tl.constexpr = 4 * LANES
    lc = tl.arange(0, R)[None, :]
    acc_0 = tl.zeros([P0], tl.float32)
    acc_1 = tl.zeros([P1], tl.float32)
    for r in range(first, T, step):
        base = r.to(tl.int64) * D
        rstd = tl.load(RSTD + r)
        # Loaded first: the reduction's chunks reread them from cache.
        g_0 = tl.load(GRAD_OUT + base + c_0, mask=m_0, other=0.0)
        g_1 = tl.load(GRAD_OUT + base + c_1, mask=m_1, other=0.0)
        x_0 = tl.load(H + base + c_0, mask=m_0, other=0.0)
        x_1 = tl.load(H + base + c_1, mask=m_1, other=0.0)
        grad_h_0 = tl.load(GRAD_H + base + c_0, mask=m_0, other=0.0)
        grad_h_1 = tl.load(GRAD_H + base + c_1, mask=m_1, other=0.0)
        # The rsqrt's gradient: (g * scale) . x in ATen's row order.
        s = tl.zeros([1, R], tl.float32)
        for c0 in tl.range(0, D, R, loop_unroll_factor=UNROLL):
            m = c0 + lc < D
            gc = _load_f32(GRAD_OUT, base + c0 + lc, m)
            sc = 1.0 + _load_f32(W, c0 + lc, m)
            s += (gc * sc) * _load_f32(H, base + c0 + lc, m)
        coef = (
            (lane_tree(lane_chain(s, 1, LANES, 4), 1, LANES) * -0.5)
            * ((rstd * rstd) * rstd)
        ) * (1.0 / D)
        g_0 = g_0.to(tl.float32)
        g_1 = g_1.to(tl.float32)
        x_0 = x_0.to(tl.float32)
        x_1 = x_1.to(tl.float32)
        scale_0 = 1.0 + _load_f32(W, c_0, m_0)
        scale_1 = 1.0 + _load_f32(W, c_1, m_1)
        _input_grad(GRAD_IN, base + c_0, m_0, g_0, x_0, grad_h_0, scale_0, rstd, coef)
        _input_grad(GRAD_IN, base + c_1, m_1, g_1, x_1, grad_h_1, scale_1, rstd, coef)
        if WEIGHT:
            acc_0 += g_0 * (x_0 * rstd)
            acc_1 += g_1 * (x_1 * rstd)
    if WEIGHT:
        tl.store(ACC + p * D + c_0, acc_0, mask=m_0)
        tl.store(ACC + p * D + c_1, acc_1, mask=m_1)


@triton.jit
def _fold_kernel(
    ACC, PART, ctas_per_warp, D: tl.constexpr, BH: tl.constexpr, CB: tl.constexpr
):
    # CTA z's result for its columns from its 4 * BH accumulators.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    m = cmask[None, :]
    a = ACC + (z * BH + tl.arange(0, BH)[:, None]) * (4 * D) + cols[None, :]
    a0 = tl.load(a, mask=m, other=0.0)
    a1 = tl.load(a + D, mask=m, other=0.0)
    a2 = tl.load(a + 2 * D, mask=m, other=0.0)
    a3 = tl.load(a + 3 * D, mask=m, other=0.0)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, D, ctas_per_warp, BH, CB)


@triton.jit
def _weight_partial_kernel(
    GRAD_OUT,
    H,
    RSTD,
    PART,
    T,
    stride,
    ctas_per_warp,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's sum over rows of grad.float() * (x * rstd): warp y adds
    # rows y + z * BH + (4 j + i) * stride into accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r0 = start + 4 * j * stride
        r1 = r0 + stride
        r2 = r1 + stride
        r3 = r2 + stride
        m0 = (r0 < T)[:, None] & cmask[None, :]
        m1 = (r1 < T)[:, None] & cmask[None, :]
        m2 = (r2 < T)[:, None] & cmask[None, :]
        m3 = (r3 < T)[:, None] & cmask[None, :]
        o0 = r0[:, None] * D + cols[None, :]
        o1 = r1[:, None] * D + cols[None, :]
        o2 = r2[:, None] * D + cols[None, :]
        o3 = r3[:, None] * D + cols[None, :]
        g0 = _load_f32(GRAD_OUT, o0, m0)
        g1 = _load_f32(GRAD_OUT, o1, m1)
        g2 = _load_f32(GRAD_OUT, o2, m2)
        g3 = _load_f32(GRAD_OUT, o3, m3)
        x0 = _load_f32(H, o0, m0)
        x1 = _load_f32(H, o1, m1)
        x2 = _load_f32(H, o2, m2)
        x3 = _load_f32(H, o3, m3)
        s0 = tl.load(RSTD + r0, mask=r0 < T, other=0.0)[:, None]
        s1 = tl.load(RSTD + r1, mask=r1 < T, other=0.0)[:, None]
        s2 = tl.load(RSTD + r2, mask=r2 < T, other=0.0)[:, None]
        s3 = tl.load(RSTD + r3, mask=r3 < T, other=0.0)[:, None]
        # masked rows load 0: +0 products leave an accumulator unchanged
        a0 += g0 * (x0 * s0)
        a1 += g1 * (x1 * s1)
        a2 += g2 * (x2 * s2)
        a3 += g3 * (x3 * s3)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, D, ctas_per_warp, BH, CB)


def covers(residual_TD, delta_TD, weight_D) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``residual_TD``
    and ``delta_TD`` [T, D] and bf16 ``weight_D`` [D], where ATen's row order
    is ``row_sum_order``'s (T >= 16, D a multiple of 4 from 128 to 16384)."""
    return (
        residual_TD.dtype == torch.bfloat16
        and delta_TD.dtype == torch.bfloat16
        and weight_D.dtype == torch.bfloat16
        and residual_TD.dim() == 2
        and delta_TD.shape == residual_TD.shape
        and weight_D.shape == (residual_TD.shape[1],)
        and row_sum_order.config(*residual_TD.shape, element_size=4) is not None
        and residual_TD.is_contiguous()
        and delta_TD.is_contiguous()
        and weight_D.is_contiguous()
    )


def _row_layout(d: int) -> dict:
    # The row's pieces, ATen's lanes, and the warps.
    p0 = 1 << (d.bit_length() - 1)
    p1 = triton.next_power_of_2(d - p0) if d > p0 else 1
    lanes = row_sum_order.config(row_sum_order.MIN_ROWS, d, 4).lanes
    warps = max(1, min(16, (p0 + p1) // _ROW_VALUES_PER_WARP[lanes]))
    return dict(
        D=d,
        P0=p0,
        P1=p1,
        LANES=lanes,
        UNROLL=_CHUNK_UNROLL,
        num_warps=1 << (warps.bit_length() - 1),
    )


def forward(residual_TD, delta_TD, weight_D, *, eps: float):
    """``(h_TD, out_TD, rstd_T)``."""
    t, d = residual_TD.shape
    h = torch.empty_like(residual_TD)
    out = torch.empty_like(residual_TD)
    rstd = torch.empty(t, device=residual_TD.device, dtype=torch.float32)
    _forward_kernel[(t,)](
        residual_TD,
        delta_TD,
        weight_D,
        h,
        out,
        rstd,
        row_sum_order.mean_factor(t, d),
        eps,
        **_row_layout(d),
        **_OPTIONS,
    )
    return h, out, rstd


def backward(grad_out_TD, grad_h_TD, h_TD, weight_D, rstd_T):
    """``(grad_in_TD, grad_weight_D)``: the gradient of ``residual_TD`` (and
    ``delta_TD``), and of ``weight_D``."""
    t, d = h_TD.shape
    dev = h_TD.device
    grad_in = torch.empty_like(h_TD)
    layout = _row_layout(d)
    sums = torch.empty(1, d, device=dev, dtype=torch.float32)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    for k, (row0, n) in enumerate(row_pieces(t, d, element_size=4)):
        height, ctas, stride = column_sum_config(n, d, dev)
        part = partials(1, d, height, ctas, dev)
        rows = slice(row0, row0 + n)
        accumulators = ctas * height * 4
        if accumulators >= sm_count and n >= _MIN_ROWS_PER_ACCUMULATOR * accumulators:
            acc = torch.empty(accumulators, d, device=dev, dtype=torch.float32)
            _backward_kernel[(accumulators,)](
                grad_out_TD[rows],
                grad_h_TD[rows],
                h_TD[rows],
                weight_D,
                rstd_T[rows],
                grad_in[rows],
                acc,
                n,
                stride,
                BH=height,
                WEIGHT=True,
                **layout,
                **_OPTIONS,
            )
            _fold_kernel[(triton.cdiv(d, _COLUMNS), ctas)](
                acc,
                part,
                part.shape[-1],
                D=d,
                BH=height,
                CB=_COLUMNS,
                num_warps=max(1, height * _COLUMNS // 128),
                **_OPTIONS,
            )
        else:
            # One program per row, then the products again in the column
            # order.
            _backward_kernel[(n,)](
                grad_out_TD[rows],
                grad_h_TD[rows],
                h_TD[rows],
                weight_D,
                rstd_T[rows],
                grad_in[rows],
                None,
                n,
                0,
                BH=1,
                WEIGHT=False,
                **layout,
                **_OPTIONS,
            )
            _weight_partial_kernel[(triton.cdiv(d, _COLUMNS), ctas)](
                grad_out_TD[rows],
                h_TD[rows],
                rstd_T[rows],
                part,
                n,
                stride,
                part.shape[-1],
                D=d,
                BH=height,
                CB=_COLUMNS,
                num_warps=max(1, height * _COLUMNS // 128),
                **_OPTIONS,
            )
        combine(part, sums, ctas, accumulate=k > 0)
    return grad_in, sums[0].to(weight_D.dtype)
