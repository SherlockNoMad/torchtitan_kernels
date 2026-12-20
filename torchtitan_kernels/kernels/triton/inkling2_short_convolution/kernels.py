# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``inkling2_short_convolution`` that match its native
reference bit for bit on the validated environment below.

Dims: T tokens, D channels, K = 4 taps. Tap k reads token ``t - lag``,
``lag = K - 1 - k``; it is +0 where ``lag > positions_T[t]`` (a token before
the document) or ``t - lag < 0``.

Native pads ``x.float()``, unfolds it into ``[T, D, K]`` windows,
``masked_fill``s the masked taps with +0, multiplies by the fp32 weight, sums
over K, adds ``x.float()`` and divides by the Python float ``sqrt(K + 1)``.
These kernels reproduce every rounding:

- Forward: ``p_k = win_k * w_k`` in fp32, ``conv = (p0 + p2) + (p1 + p3)``
  (ATen's sum over 4 contiguous elements; its accumulators start at +0, so a
  -0 sum is +0), then
  ``bf16((conv + xf) * inv)`` with ``inv = 1 / fp32(sqrt(K + 1))``: ATen
  divides by a CPU scalar as a multiply by its fp32 reciprocal.
- ``x``'s gradient: ``g = float(dy) * inv`` (the division's backward, the same
  multiply). The residual's part is ``bf16(g)``. The taps' part is
  ``unfold_backward``'s sum over the windows that hold token s, in window
  order from a zero tensor, ``(((0 + c_s) + c_s+1) + c_s+2) + c_s+3`` with
  ``c_t = g[t] * w_k`` (k the tap of token s in window t; +0 where that tap
  is masked, ``masked_fill``'s backward, and no term past T), rounded to bf16.
  Autograd adds the two parts in bf16.
- The weight's gradient: the exact fp32 products ``g[t, d] * win[t, d, k]``
  summed over T in the order of ATen's reduction over dim 0 of a contiguous
  fp32 ``[T, D * K]`` (the multiply's ``sum_to_size``;
  ``kernels/triton/column_sum_order.py``). The fp32 weight takes the sums as
  they are.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The column sum's order is a property of ATen's
reduction and the GPU's SM count; other torch builds or GPUs can change it.
"""

import math

import numpy as np
import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine_partials,
    partials,
    row_pieces,
    store_partials,
)

# The taps every Inkling 2 flavor uses; the forward's sum order is ATen's for
# 4 elements.
TAPS = 4


@triton.jit
def _row(PTR, row, cols, cmask, T, D: tl.constexpr):
    # Row `row` of a [T, D] tensor as fp32 (zeros outside [0, T)).
    inside = (row >= 0) & (row < T)
    return tl.load(PTR + row * D + cols, mask=cmask & inside, other=0.0).to(tl.float32)


@triton.jit
def _weights(W, cols, cmask, K: tl.constexpr):
    # The fp32 taps of channels cols, by lag: one [BC, K] load (a vector per
    # channel), split in registers.
    w = tl.load(
        W + cols[:, None] * K + tl.arange(0, K)[None, :], mask=cmask[:, None], other=0.0
    )
    w01, w23 = tl.split(tl.reshape(w, [cols.shape[0], 2, 2]))  # k = 2 a + b
    w0, w2 = tl.split(w01)
    w1, w3 = tl.split(w23)
    # k = K - 1 - lag
    return (w3, w2, w1, w0)


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    W,
    POS,
    OUT,
    T,
    inv,
    D: tl.constexpr,
    K: tl.constexpr,
    BC: tl.constexpr,
    RP: tl.constexpr,
):
    # Rows [t0, t0 + RP) of a strip of BC channels: every row of x they read,
    # from t0 - K + 1, is loaded once, up front, before the stores (the
    # compiler doesn't move loads past them). Tap k of row t reads row
    # t - lag, lag = K - 1 - k.
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = cols < D
    t0 = tl.program_id(0).to(tl.int64) * RP
    ws = _weights(W, cols, cmask, K)
    xs = ()  # xs[k]: row t0 - K + 1 + k
    for k in tl.static_range(RP + K - 1):
        xs = xs + (_row(X, t0 - K + 1 + k, cols, cmask, T, D),)
    ps = ()
    for u in tl.static_range(RP):
        ps = ps + (tl.load(POS + t0 + u, mask=t0 + u < T, other=0),)
    for u in tl.static_range(RP):
        t = t0 + u
        x0 = xs[u + K - 1]
        pos = ps[u]
        # ATen's sum over k, (p0 + p2) + (p1 + p3), adds into accumulators
        # that start at +0, which only turns a -0 sum into +0. Rows whose
        # taps all read their rows (most) skip the masks.
        if (t >= K - 1) & (pos >= K - 1):
            p0 = xs[u] * ws[3]
            p1 = xs[u + 1] * ws[2]
            p2 = xs[u + 2] * ws[1]
        else:
            p0 = tl.where((t >= 3) & (pos >= 3), xs[u], 0.0) * ws[3]
            p1 = tl.where((t >= 2) & (pos >= 2), xs[u + 1], 0.0) * ws[2]
            p2 = tl.where((t >= 1) & (pos >= 1), xs[u + 2], 0.0) * ws[1]
        p3 = x0 * ws[0]
        conv = ((p0 + p2) + (p1 + p3)) + 0.0
        out = (conv + x0) * inv
        tl.store(OUT + t * D + cols, out.to(tl.bfloat16), mask=cmask & (t < T))


@TritonLauncher
@triton.jit
def _grad_x_kernel(
    DY,
    W,
    POS,
    GX,
    T,
    inv,
    D: tl.constexpr,
    K: tl.constexpr,
    BC: tl.constexpr,
    RP: tl.constexpr,
):
    # Rows [s0, s0 + RP) of a strip of BC channels. Row s's taps are read by
    # rows s .. s + K - 1 (lag 0 .. K - 1), added in that order from +0; every
    # dy row they need, from s0, is loaded once, up front, before the stores.
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = cols < D
    s0 = tl.program_id(0).to(tl.int64) * RP
    ws = _weights(W, cols, cmask, K)
    gs = ()  # gs[k]: g of row s0 + k
    ps = ()
    for k in tl.static_range(RP + K - 1):
        gs = gs + (_row(DY, s0 + k, cols, cmask, T, D) * inv,)
        ps = ps + (tl.load(POS + s0 + k, mask=s0 + k < T, other=0),)
    for u in tl.static_range(RP):
        s = s0 + u
        tap = tl.zeros([BC], tl.float32)
        for lag in tl.static_range(K):
            keep = (s + lag < T) & (ps[u + lag] >= lag)
            tap = tap + tl.where(keep, gs[u + lag] * ws[lag], 0.0)
        grad = tap.to(tl.bfloat16).to(tl.float32) + gs[u].to(tl.bfloat16).to(tl.float32)
        tl.store(GX + s * D + cols, grad.to(tl.bfloat16), mask=cmask & (s < T))


@TritonLauncher
@triton.jit
def _column_kernel(
    DY,
    X,
    POS,
    PART,
    row0,
    n,
    stride,
    part_strides,
    inv,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's column sum over the n rows from row0 of the fp32
    # products g * win_k (column_sum_order's order, for each of the K taps'
    # columns): warp y sums rows y + z * BH + (4 j + i) * stride into
    # accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    start = tl.arange(0, BH) + z * BH
    # acc[k * 4 + i]: tap k's accumulator i
    acc = ()
    for _ in tl.static_range(4 * K):
        acc = acc + (tl.zeros([BH, CB], tl.float32),)
    for j in range(0, tl.cdiv(n, 4 * stride)):
        # products[i * K + k]
        products = ()
        for i in tl.static_range(4):
            r = start + (4 * j + i) * stride
            rows = (row0 + r).to(tl.int64)
            row_mask = r < n
            mask = row_mask[:, None] & cmask[None, :]
            g = tl.load(DY + rows[:, None] * D + cols[None, :], mask=mask, other=0.0)
            g = g.to(tl.float32) * inv
            pos = tl.load(POS + rows, mask=row_mask, other=0)
            for k in tl.static_range(K):
                lag = K - 1 - k
                src = rows - lag
                ok = (src >= 0) & (pos >= lag)
                win = tl.load(
                    X + src[:, None] * D + cols[None, :],
                    mask=mask & ok[:, None],
                    other=0.0,
                ).to(tl.float32)
                products = products + (g * win,)
        new_acc = ()
        for k in tl.static_range(K):
            for i in tl.static_range(4):
                new_acc = new_acc + (acc[k * 4 + i] + products[i * K + k],)
        acc = new_acc
    for k in tl.static_range(K):
        store_partials(
            PART + k * part_strides[0],
            acc[k * 4],
            acc[k * 4 + 1],
            acc[k * 4 + 2],
            acc[k * 4 + 3],
            z,
            cols,
            cmask,
            part_strides,
            BH,
            CB,
        )


@TritonLauncher
@triton.jit
def _weight_grad_kernel(
    PART,
    GRAD_W,
    ctas,
    part_strides,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # Each tap's column sum from its CTAs' results, into the [D, 1, K]
    # gradient, added onto it for a later row piece.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < D
    for k in tl.static_range(K):
        s = combine_partials(
            PART + k * part_strides[0], ctas, cols, cmask, part_strides, BH, CB, UNROLL
        )
        if ACCUMULATE:
            s = tl.load(GRAD_W + cols * K + k, mask=cmask, other=0.0) + s
        tl.store(GRAD_W + cols * K + k, s, mask=cmask)


def covers(
    x_TD: torch.Tensor, weight_DCK: torch.Tensor, positions_T: torch.Tensor
) -> bool:
    """Whether these kernels take the inputs: a contiguous bf16 ``x_TD``
    ``[T, D]`` (T >= 1), a contiguous fp32 ``weight_DCK`` ``[D, 1, 4]`` and
    contiguous int64 ``positions_T`` ``[T]``, all on one CUDA device."""
    if x_TD.dim() != 2 or weight_DCK.dim() != 3 or positions_T.dim() != 1:
        return False
    num_tokens, channels = x_TD.shape
    return (
        x_TD.dtype == torch.bfloat16
        and weight_DCK.dtype == torch.float32
        and positions_T.dtype == torch.int64
        and weight_DCK.shape == (channels, 1, TAPS)
        and positions_T.shape == (num_tokens,)
        and num_tokens >= 1
        and x_TD.is_cuda
        and x_TD.device == weight_DCK.device == positions_T.device
        and x_TD.is_contiguous()
        and weight_DCK.is_contiguous()
        and positions_T.is_contiguous()
    )


def _inverse_scale(kernel_size: int) -> float:
    """``1 / fp32(sqrt(K + 1))`` in fp32, as ATen's division by the Python
    float computes it; exact as a Python float, which Triton passes as fp32."""
    return float(np.float32(1.0) / np.float32(math.sqrt(kernel_size + 1)))


# Launch shapes (the best of a sweep at 16k tokens); the arithmetic order
# doesn't depend on them.
_FORWARD = dict(BC=512, RP=8, num_warps=2)
_GRAD_X = dict(BC=256, RP=4, num_warps=2)
_COLUMNS = dict(CB=64, num_warps=2)
_FINAL_UNROLL = 4


def forward(
    x_TD: torch.Tensor, weight_DCK: torch.Tensor, positions_T: torch.Tensor
) -> torch.Tensor:
    num_tokens, channels = x_TD.shape
    out = torch.empty_like(x_TD)
    grid = (
        cdiv(num_tokens, _FORWARD["RP"]),
        cdiv(channels, _FORWARD["BC"]),
    )
    _forward_kernel[grid](
        x_TD,
        weight_DCK,
        positions_T,
        out,
        num_tokens,
        _inverse_scale(TAPS),
        D=channels,
        K=TAPS,
        enable_fp_fusion=False,
        enable_reflect_ftz=False,
        **_FORWARD,
    )
    return out


def backward(
    grad_TD: torch.Tensor,
    x_TD: torch.Tensor,
    weight_DCK: torch.Tensor,
    positions_T: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(grad_x_TD, grad_weight_DCK)`` from a contiguous output gradient."""
    num_tokens, channels = x_TD.shape
    device = x_TD.device
    inv = _inverse_scale(TAPS)
    common = dict(D=channels, K=TAPS, enable_fp_fusion=False, enable_reflect_ftz=False)
    grad_x = torch.empty_like(x_TD)
    grid = (
        cdiv(num_tokens, _GRAD_X["RP"]),
        cdiv(channels, _GRAD_X["BC"]),
    )
    _grad_x_kernel[grid](
        grad_TD, weight_DCK, positions_T, grad_x, num_tokens, inv, **common, **_GRAD_X
    )
    grad_weight = torch.empty_like(weight_DCK)
    cb = _COLUMNS["CB"]
    # ATen sums the products as a [T, D * K] fp32 tensor.
    pieces = row_pieces(num_tokens, channels * TAPS, element_size=4)
    for p, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, channels * TAPS, device)
        part = partials(TAPS, channels, height, ctas, device)
        _column_kernel[(cdiv(channels, cb), ctas)](
            grad_TD,
            x_TD,
            positions_T,
            part,
            row0,
            n,
            stride,
            part.stride(),
            inv,
            BH=height,
            **common,
            **_COLUMNS,
        )
        final_cb = min(next_power_of_2(channels), max(1, 32 // height), 128)
        _weight_grad_kernel[(cdiv(channels, final_cb),)](
            part,
            grad_weight,
            ctas,
            part.stride(),
            BH=height,
            CB=final_cb,
            UNROLL=_FINAL_UNROLL,
            ACCUMULATE=p > 0,
            num_warps=max(1, min(16, height * final_cb // 32)),
            **common,
        )
    return grad_x, grad_weight
