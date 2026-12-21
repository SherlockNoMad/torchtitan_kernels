# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``inkling2_dynamic_convolution`` that match its native
reference bit for bit on the validated environment below.

Dims: T tokens, D = J * N channels, J KV heads of N channels, K = 4 taps in
lag order. Tap l of token t reads token ``t - l``; it is +0 where
``l > positions_T[t]`` (a token before the document) or ``t - l < 0``. Its
weight is ``w[t, d, l] = float(static_KD[l, d]) + float(taps_TJK[t, d // N,
l])``.

Native pads ``x.float()``, unfolds it into ``[T, D, K]`` windows,
``masked_fill``s the masked taps with +0, flips them into a contiguous
``[T, J, N, K]`` in lag order, multiplies by the weights, sums over K, adds
``x.float()`` and divides by the Python float ``sqrt(2 K + 1)``. These kernels
reproduce every rounding:

- Forward: ``p_l = win_l * w_l`` in fp32, ``conv = (p0 + p2) + (p1 + p3)``
  (ATen's sum over 4 contiguous elements; its accumulators start at +0, so a
  -0 sum is +0), then ``bf16((conv + xf) * inv)`` with
  ``inv = 1 / fp32(sqrt(2 K + 1))``: ATen divides by a CPU scalar as a
  multiply by its fp32 reciprocal.
- ``x``'s gradient: ``g = float(dy) * inv``. The residual's part is
  ``bf16(g)``. The taps' part is ``unfold_backward``'s sum over the windows
  that hold token s, in window order from a zero tensor,
  ``(((0 + c_s) + c_s+1) + c_s+2) + c_s+3`` with ``c_t = g[t] * w[t, :, t - s]``
  (+0 where that tap is masked, and no term past T), rounded to bf16.
  Autograd adds the two parts in bf16.
- ``taps_TJK``'s gradient: the fp32 products ``v = g[t, d] * win[t, d, l]``
  summed over each head's N channels (the add's ``sum_to_size`` over dim 2
  of the contiguous ``[T, J, N, K]``), in ATen's order for that reduction:
  the reduced dim isn't the fastest, so each thread takes the K outputs of
  one ``(t, j)`` and ``H`` warps split the N channels (``H`` and the split
  from ``column_sum_config(N, T * J * K)``, never more than one CTA); warp y
  adds channels ``y + (4 m + i) H`` into accumulator i, then
  ``((a0 + a1) + a2) + a3``, then the warps' halving tree. Rounded to bf16.
- ``static_KD``'s gradient: the same products summed over T in the order of
  ATen's reduction over dim 0 of a contiguous fp32 ``[T, D * K]``
  (``kernels/triton/column_sum_order.py``), rounded to ``static_KD``'s dtype.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The reductions' orders are properties of ATen's
reduction and the GPU's SM count; other torch builds or GPUs can change them.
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
# The head widths these kernels take: a power of two, one tile per head. Up
# to 128 channels, ATen's sum over a head splits them over at most 8 warps.
MIN_HEAD_DIM = 4
MAX_HEAD_DIM = 128


@triton.jit
def _x_row(X, row, cols, cmask, T, D: tl.constexpr):
    # Row `row` of x as fp32 (zeros outside [0, T)).
    inside = (row >= 0) & (row < T)
    return tl.load(X + row * D + cols, mask=cmask & inside, other=0.0).to(tl.float32)


@triton.jit
def _taps_row(TP, row, h, hmask, T, J: tl.constexpr, K: tl.constexpr):
    # Row `row` of taps_TJK as fp32, K vectors [HB, 1] (zeros past T).
    taps = ()
    for lag in tl.static_range(K):
        tp = tl.load(TP + (row * J + h) * K + lag, mask=hmask & (row < T), other=0.0)
        taps = taps + (tp.to(tl.float32)[:, None],)
    return taps


@triton.jit
def _conv_row(x0, x1, x2, x3, ws, taps, t, pos):
    # fp32 conv of row t from rows t - l (x_l): p_l = win_l * (static_l +
    # tap_l), (p0 + p2) + (p1 + p3); rows whose taps all read their rows
    # (most) skip the masks. ATen's sum adds into accumulators that start at
    # +0, which only turns a -0 sum into +0.
    if (t >= 3) & (pos >= 3):
        p1 = x1 * (ws[1] + taps[1])
        p2 = x2 * (ws[2] + taps[2])
        p3 = x3 * (ws[3] + taps[3])
    else:
        p1 = tl.where((t >= 1) & (pos >= 1), x1, 0.0) * (ws[1] + taps[1])
        p2 = tl.where((t >= 2) & (pos >= 2), x2, 0.0) * (ws[2] + taps[2])
        p3 = tl.where((t >= 3) & (pos >= 3), x3, 0.0) * (ws[3] + taps[3])
    p0 = x0 * (ws[0] + taps[0])
    return ((p0 + p2) + (p1 + p3)) + 0.0


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    S,
    TP,
    POS,
    OUT,
    T,
    inv,
    D: tl.constexpr,
    N: tl.constexpr,
    J: tl.constexpr,
    K: tl.constexpr,
    HB: tl.constexpr,
    RP: tl.constexpr,
):
    # Rows [t0, t0 + RP) of a strip of HB heads ([HB, N] tiles): every row
    # of x they read, from t0 - K + 1, is loaded once, up front; tap l of
    # row t reads row t - l.
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    hmask = h < J
    cols = h[:, None] * N + tl.arange(0, N)[None, :]
    cmask = hmask[:, None]
    t0 = tl.program_id(0).to(tl.int64) * RP
    ws = ()
    for lag in tl.static_range(K):
        st = tl.load(S + lag * D + cols, mask=cmask, other=0.0)
        ws = ws + (st.to(tl.float32),)
    # rows[k]: row t0 - K + 1 + k. Every load precedes the stores, which
    # the compiler can't move loads past.
    rows = ()
    for k in tl.static_range(RP + K - 1):
        rows = rows + (_x_row(X, t0 - K + 1 + k, cols, cmask, T, D),)
    ps = ()
    taps = ()
    for u in tl.static_range(RP):
        ps = ps + (tl.load(POS + t0 + u, mask=t0 + u < T, other=0),)
        taps = taps + _taps_row(TP, t0 + u, h, hmask, T, J, K)
    for u in tl.static_range(RP):
        t = t0 + u
        x0 = rows[u + K - 1]
        taps_u = (taps[u * K], taps[u * K + 1], taps[u * K + 2], taps[u * K + 3])
        conv = _conv_row(
            x0, rows[u + K - 2], rows[u + K - 3], rows[u], ws, taps_u, t, ps[u]
        )
        out = (conv + x0) * inv
        tl.store(OUT + t * D + cols, out.to(tl.bfloat16), mask=cmask & (t < T))


@triton.jit
def _taps_tree(acc, BT: tl.constexpr, H: tl.constexpr):
    """``[BT, 4 H]`` accumulators of BT rows (column ``i H + y``: warp y's
    accumulator i) -> ``[BT]``: ``((a0 + a1) + a2) + a3`` per warp, then ATen's
    ``block_y_reduce`` halving tree over the H warps."""
    a = tl.reshape(tl.permute(tl.reshape(acc, [BT, 4, H]), [0, 2, 1]), [BT, H, 2, 2])
    even, odd = tl.split(a)  # i = 2 i1 + i0: i0 = 0, 1
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    w = ((a0 + a1) + a2) + a3
    # w[y] += w[y + o] for o = H / 2, .., 1 (a sum of 2 is one add)
    if H >= 8:
        w = tl.sum(tl.reshape(w, [BT, 2, 4]), axis=1)
    if H >= 4:
        w = tl.sum(tl.reshape(w, [BT, 2, 2]), axis=1)
    if H >= 2:
        w = tl.sum(tl.reshape(w, [BT, 2, 1]), axis=1)
    return tl.reshape(w, [BT])


@TritonLauncher
@triton.jit
def _grad_x_taps_kernel(
    DY,
    X,
    S,
    TP,
    POS,
    GX,
    GTP,
    T,
    inv,
    D: tl.constexpr,
    N: tl.constexpr,
    J: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    # Rows s of head j, in chunks of CW = 4 H channels: chunk m holds the
    # channels n = y + (4 m + i) H of warp y's accumulator i in ATen's sum
    # over N, so the taps' accumulators add the chunks in order.
    CW: tl.constexpr = 4 * H
    s = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    j = tl.program_id(1)
    smask = s < T
    pos_s = tl.load(POS + s, mask=smask, other=0)
    # Row s's taps are read by rows s .. s + K - 1 (lag 0 .. K - 1).
    pos_t = ()
    tp_t = ()
    for lag in tl.static_range(K):
        t = s + lag
        valid = t < T
        pos_t = pos_t + (tl.load(POS + t, mask=valid, other=0),)
        tp = tl.load(TP + (t * J + j) * K + lag, mask=valid, other=0.0)
        tp_t = tp_t + (tp.to(tl.float32),)
    acc = ()
    for _ in tl.static_range(K):
        acc = acc + (tl.zeros([BT, CW], tl.float32),)
    for m in tl.static_range(N // CW):
        d = j * N + m * CW + tl.arange(0, CW)
        tap = tl.zeros([BT, CW], tl.float32)
        for lag in tl.static_range(K):
            t = s + lag
            valid = t < T
            g = tl.load(
                DY + t[:, None] * D + d[None, :], mask=valid[:, None], other=0.0
            )
            g = g.to(tl.float32) * inv
            if lag == 0:
                g_s = g
            st = tl.load(S + lag * D + d).to(tl.float32)
            keep = valid & (pos_t[lag] >= lag)
            c = g * (st[None, :] + tp_t[lag][:, None])
            tap = tap + tl.where(keep[:, None], c, 0.0)
        grad = tap.to(tl.bfloat16).to(tl.float32) + g_s.to(tl.bfloat16).to(tl.float32)
        tl.store(
            GX + s[:, None] * D + d[None, :], grad.to(tl.bfloat16), mask=smask[:, None]
        )
        new_acc = ()
        for lag in tl.static_range(K):
            src = s - lag
            ok = smask & (src >= 0) & (pos_s >= lag)
            win = tl.load(
                X + src[:, None] * D + d[None, :], mask=ok[:, None], other=0.0
            )
            new_acc = new_acc + (acc[lag] + g_s * win.to(tl.float32),)
        acc = new_acc
    for lag in tl.static_range(K):
        total = _taps_tree(acc[lag], BT, H)
        tl.store(GTP + (s * J + j) * K + lag, total.to(tl.bfloat16), mask=smask)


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
    # products g * win_l (column_sum_order's order, for each of the K taps'
    # columns): warp y sums rows y + z * BH + (4 j + i) * stride into
    # accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    start = tl.arange(0, BH) + z * BH
    # acc[l * 4 + i]: tap l's accumulator i
    acc = ()
    for _ in tl.static_range(4 * K):
        acc = acc + (tl.zeros([BH, CB], tl.float32),)
    for j in range(0, tl.cdiv(n, 4 * stride)):
        # products[i * K + l]
        products = ()
        for i in tl.static_range(4):
            r = start + (4 * j + i) * stride
            rows = (row0 + r).to(tl.int64)
            row_mask = r < n
            mask = row_mask[:, None] & cmask[None, :]
            g = tl.load(DY + rows[:, None] * D + cols[None, :], mask=mask, other=0.0)
            g = g.to(tl.float32) * inv
            pos = tl.load(POS + rows, mask=row_mask, other=0)
            for lag in tl.static_range(K):
                src = rows - lag
                ok = (src >= 0) & (pos >= lag)
                win = tl.load(
                    X + src[:, None] * D + cols[None, :],
                    mask=mask & ok[:, None],
                    other=0.0,
                ).to(tl.float32)
                products = products + (g * win,)
        new_acc = ()
        for lag in tl.static_range(K):
            for i in tl.static_range(4):
                new_acc = new_acc + (acc[lag * 4 + i] + products[i * K + lag],)
        acc = new_acc
    for lag in tl.static_range(K):
        store_partials(
            PART + lag * part_strides[0],
            acc[lag * 4],
            acc[lag * 4 + 1],
            acc[lag * 4 + 2],
            acc[lag * 4 + 3],
            z,
            cols,
            cmask,
            part_strides,
            BH,
            CB,
        )


@TritonLauncher
@triton.jit
def _static_grad_kernel(
    PART,
    PREV,
    OUT,
    ctas,
    part_strides,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # Each tap's column sum from its CTAs' results, plus the earlier row
    # pieces' fp32 sum PREV [K, D] with ACCUMULATE, stored to OUT [K, D]
    # (the gradient, rounded to its dtype, or PREV for a later piece).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < D
    for lag in tl.static_range(K):
        s = combine_partials(
            PART + lag * part_strides[0],
            ctas,
            cols,
            cmask,
            part_strides,
            BH,
            CB,
            UNROLL,
        )
        if ACCUMULATE:
            s = tl.load(PREV + lag * D + cols, mask=cmask, other=0.0) + s
        tl.store(OUT + lag * D + cols, s.to(OUT.dtype.element_ty), mask=cmask)


def covers(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``x_TD``
    ``[T, D]`` (T >= 1) and ``taps_TJK`` ``[T, J, 4]`` with a head width
    ``N = D / J`` a power of two from 4 to 128, a contiguous bf16 or fp32
    ``static_KD`` ``[4, D]``, and contiguous int64 ``positions_T`` ``[T]``,
    all on one CUDA device."""
    if (
        x_TD.dim() != 2
        or static_KD.dim() != 2
        or taps_TJK.dim() != 3
        or positions_T.dim() != 1
    ):
        return False
    num_tokens, channels = x_TD.shape
    heads = taps_TJK.shape[1]
    head_dim = channels // heads if heads > 0 else 0
    return (
        x_TD.dtype == taps_TJK.dtype == torch.bfloat16
        and static_KD.dtype in (torch.bfloat16, torch.float32)
        and positions_T.dtype == torch.int64
        and taps_TJK.shape == (num_tokens, heads, TAPS)
        and static_KD.shape == (TAPS, channels)
        and positions_T.shape == (num_tokens,)
        and num_tokens >= 1
        and heads >= 1
        and head_dim * heads == channels
        and MIN_HEAD_DIM <= head_dim <= MAX_HEAD_DIM
        and head_dim & (head_dim - 1) == 0
        and x_TD.is_cuda
        and x_TD.device == static_KD.device == taps_TJK.device == positions_T.device
        and x_TD.is_contiguous()
        and static_KD.is_contiguous()
        and taps_TJK.is_contiguous()
        and positions_T.is_contiguous()
    )


def _inverse_scale(kernel_size: int) -> float:
    """``1 / fp32(sqrt(2 K + 1))`` in fp32, as ATen's division by the Python
    float computes it; exact as a Python float, which Triton passes as fp32."""
    return float(np.float32(1.0) / np.float32(math.sqrt(2 * kernel_size + 1)))


# Launch shapes (the best of a sweep at 16k tokens); the arithmetic order
# doesn't depend on them.
_FORWARD = dict(BC=512, RP=4, num_warps=2)
_GRAD_X = dict(BT=8, num_warps=1)
_COLUMNS = dict(CB=64, num_warps=2)
_FINAL_UNROLL = 4


def forward(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
) -> torch.Tensor:
    num_tokens, channels = x_TD.shape
    heads = taps_TJK.shape[1]
    head_dim = channels // heads
    heads_per_strip = max(1, min(heads, _FORWARD["BC"] // head_dim))
    out = torch.empty_like(x_TD)
    grid = (
        cdiv(num_tokens, _FORWARD["RP"]),
        cdiv(heads, heads_per_strip),
    )
    _forward_kernel[grid](
        x_TD,
        static_KD,
        taps_TJK,
        positions_T,
        out,
        num_tokens,
        _inverse_scale(TAPS),
        D=channels,
        N=head_dim,
        J=heads,
        K=TAPS,
        HB=next_power_of_2(heads_per_strip),
        RP=_FORWARD["RP"],
        num_warps=_FORWARD["num_warps"],
        enable_fp_fusion=False,
        enable_reflect_ftz=False,
    )
    return out


def backward(
    grad_TD: torch.Tensor,
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(grad_x_TD, grad_static_KD, grad_taps_TJK)`` from a contiguous output
    gradient."""
    num_tokens, channels = x_TD.shape
    heads = taps_TJK.shape[1]
    head_dim = channels // heads
    device = x_TD.device
    inv = _inverse_scale(TAPS)
    common = dict(D=channels, K=TAPS, enable_fp_fusion=False, enable_reflect_ftz=False)
    # ATen's sum over N: one output per thread of K, warps over N.
    taps_height, taps_ctas, _ = column_sum_config(
        head_dim, num_tokens * heads * TAPS, device
    )
    assert taps_ctas == 1 and taps_height <= 8, "ATen's sum over N <= 128"
    grad_x = torch.empty_like(x_TD)
    grad_taps = torch.empty_like(taps_TJK)
    _grad_x_taps_kernel[(cdiv(num_tokens, _GRAD_X["BT"]), heads)](
        grad_TD,
        x_TD,
        static_KD,
        taps_TJK,
        positions_T,
        grad_x,
        grad_taps,
        num_tokens,
        inv,
        N=head_dim,
        J=heads,
        H=taps_height,
        **common,
        **_GRAD_X,
    )
    grad_static = torch.empty_like(static_KD)
    cb = _COLUMNS["CB"]
    # ATen sums the products as a [T, D * K] fp32 tensor, row piece by row
    # piece, into fp32 sums it then rounds to static_KD's dtype.
    pieces = row_pieces(num_tokens, channels * TAPS, element_size=4)
    total = (
        torch.empty(TAPS, channels, device=device, dtype=torch.float32)
        if len(pieces) > 1
        else None
    )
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
        _static_grad_kernel[(cdiv(channels, final_cb),)](
            part,
            total,
            grad_static if p == len(pieces) - 1 else total,
            ctas,
            part.stride(),
            BH=height,
            CB=final_cb,
            UNROLL=_FINAL_UNROLL,
            ACCUMULATE=p > 0,
            num_warps=max(1, min(16, height * final_cb // 32)),
            **common,
        )
    return grad_x, grad_static, grad_taps
