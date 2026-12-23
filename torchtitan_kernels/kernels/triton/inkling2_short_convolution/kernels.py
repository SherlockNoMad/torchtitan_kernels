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

The backward is one launch with two kinds of programs, then a small kernel
that adds the CTAs' sums: column programs, one per ATen CTA and channel
strip, run its threads' dependent chains (one pass per accumulator, added as
ATen's thread adds its four); the rest write x's gradient on the SM slots the
long column programs leave free.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The column sum's order is a property of ATen's
reduction and the GPU's SM count; other torch builds or GPUs can change it.
"""

import math

import numpy as np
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


@triton.jit
def _grad_x_part(
    DY,
    W,
    POS,
    GX,
    T,
    inv,
    rb,
    cb,
    D: tl.constexpr,
    K: tl.constexpr,
    BC: tl.constexpr,
    RP: tl.constexpr,
):
    # Rows [s0, s0 + RP) of a strip of BC channels. Row s's taps are read by
    # rows s .. s + K - 1 (lag 0 .. K - 1), added in that order from +0; every
    # dy row they need, from s0, is loaded once, up front, before the stores.
    # Rows whose taps all read their rows (most) skip the masks.
    EVEN: tl.constexpr = D % BC == 0
    cols = cb * BC + tl.arange(0, BC)
    cmask = cols < D
    s0 = rb * RP
    ws = _weights(W, cols, cmask, K)
    p = DY + s0.to(tl.int64) * D + cols
    gs = ()  # gs[e]: g of row s0 + e
    ps = ()
    for e in tl.static_range(RP + K - 1):
        mask = s0 + e < T
        if not EVEN:
            mask = mask & cmask
        gs = gs + (tl.load(p + e * D, mask=mask, other=0.0).to(tl.float32) * inv,)
        ps = ps + (tl.load(POS + s0 + e, mask=s0 + e < T, other=-1),)
    for u in tl.static_range(RP):
        s = s0 + u
        if (ps[u] >= 0) & (ps[u + 1] >= 1) & (ps[u + 2] >= 2) & (ps[u + 3] >= 3):
            tap = ((0.0 + gs[u] * ws[0]) + gs[u + 1] * ws[1]) + gs[u + 2] * ws[2]
            tap = tap + gs[u + 3] * ws[3]
        else:
            tap = tl.zeros([BC], tl.float32)
            for lag in tl.static_range(K):
                tap = tap + tl.where(ps[u + lag] >= lag, gs[u + lag] * ws[lag], 0.0)
        grad = tap.to(tl.bfloat16).to(tl.float32) + gs[u].to(tl.bfloat16).to(tl.float32)
        q = GX + s.to(tl.int64) * D + cols
        if EVEN:
            if s0 + RP <= T:
                tl.store(q, grad.to(tl.bfloat16))
            else:
                tl.store(q, grad.to(tl.bfloat16), mask=s < T)
        else:
            tl.store(q, grad.to(tl.bfloat16), mask=cmask & (s < T))


@triton.jit
def _halves(v, PAIRS: tl.constexpr):
    # A loaded tile as fp32: with PAIRS, int32s holding bf16 channels 2c and
    # 2c + 1 split into the even and odd channels.
    if PAIRS:
        return (
            (v << 16).to(tl.float32, bitcast=True),
            (v & -65536).to(tl.float32, bitcast=True),
        )
    else:
        return (v.to(tl.float32),)


@triton.jit
def _column_part(
    DY,
    X,
    POS,
    PART,
    T,
    first,
    n,
    stride,
    part_strides,
    inv,
    cb,
    z,
    piece,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BC: tl.constexpr,
    PAIRS: tl.constexpr,
    NS: tl.constexpr,
):
    # CTA z of ATen's column sum over the n rows of row piece `piece`
    # (column_sum_order's order) for a strip of BC channels; tile row y is
    # ATen's warp y. Pass i sums rows y + z * BH + (4 j + i) * stride over j
    # into accumulator i (one per tap), and s adds the passes,
    # ((a0 + a1) + a2) + a3, as ATen's thread adds its accumulators: only one
    # accumulator per tap is live at a time. Rows load clamped into [0, T)
    # (no masked loads to pipeline); the masks select +0, masked_fill's for a
    # tap and the product's for a row past the piece. With PAIRS, bf16
    # channels 2c and 2c + 1 load as one int32 and their sums stay apart.
    H: tl.constexpr = 2 if PAIRS else 1
    DW: tl.constexpr = D // H  # loaded elements per row
    HB: tl.constexpr = BC // H
    lanes = cb * HB + tl.arange(0, HB)
    if DW % HB == 0:
        lanes = tl.max_contiguous(tl.multiple_of(lanes, HB), HB)
    else:
        lanes = tl.minimum(lanes, DW - 1)
    if PAIRS:
        DY = DY.to(tl.pointer_type(tl.int32))
        X = X.to(tl.pointer_type(tl.int32))
    row0 = first + piece * n
    PART += piece.to(tl.int64) * K * part_strides[0]
    y = tl.arange(0, BH)
    s = ()  # s[k * H + h]: tap k, half h
    for _ in tl.static_range(K * H):
        s = s + (tl.zeros([BH, HB], tl.float32),)
    for i in tl.static_range(4):
        a = ()
        for _ in tl.static_range(K * H):
            a = a + (tl.zeros([BH, HB], tl.float32),)
        for j in tl.range(0, tl.cdiv(n, 4 * stride), num_stages=NS):
            r = z * BH + (4 * j + i) * stride + y
            valid = r < n
            rows = row0 + r
            rc = tl.minimum(rows, T - 1)
            pos = tl.load(POS + rc)
            dy = tl.load(DY + rc.to(tl.int64)[:, None] * DW + lanes[None, :])
            xs = ()
            for k in tl.static_range(K):
                src = tl.maximum(rc - (K - 1 - k), 0).to(tl.int64)
                xs = xs + (tl.load(X + src[:, None] * DW + lanes[None, :]),)
            g = _halves(tl.where(valid[:, None], dy, 0), PAIRS)
            new_a = ()
            for k in tl.static_range(K):
                lag = K - 1 - k
                ok = valid & (rows >= lag) & (pos >= lag)
                win = _halves(tl.where(ok[:, None], xs[k], 0), PAIRS)
                for h in tl.static_range(H):
                    new_a = new_a + (a[k * H + h] + (g[h] * inv) * win[h],)
            a = new_a
        new_s = ()
        for q in tl.static_range(K * H):
            new_s = new_s + (s[q] + a[q],)
        s = new_s
    cols = cb * BC + tl.arange(0, BC)
    cmask = cols < D
    zero = tl.zeros([BH, BC], tl.float32)
    for k in tl.static_range(K):
        if PAIRS:
            sk = tl.reshape(tl.join(s[2 * k], s[2 * k + 1]), [BH, BC])
        else:
            sk = s[k]
        store_partials(
            PART + k * part_strides[0],
            sk,
            zero,
            zero,
            zero,
            z,
            cols,
            cmask,
            part_strides,
            BH,
            BC,
        )


@triton.jit
def _backward_kernel(
    DY,
    X,
    W,
    POS,
    GX,
    PART,
    T,
    first,
    n,
    stride,
    part_strides,
    inv,
    column_programs,
    strips,
    ctas,
    grad_x_strips,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    BC: tl.constexpr,
    PAIRS: tl.constexpr,
    NS: tl.constexpr,
    GBC: tl.constexpr,
    RP: tl.constexpr,
):
    # Programs [0, column_programs) sum the weight's columns, one per (strip,
    # CTA z, row piece); the rest write x's gradient, RP rows of GBC channels
    # each. The column programs, launched first, run long dependent chains
    # at low occupancy; x's gradient fills the SMs' slots they leave.
    pid = tl.program_id(0)
    if pid < column_programs:
        _column_part(
            DY,
            X,
            POS,
            PART,
            T,
            first,
            n,
            stride,
            part_strides,
            inv,
            pid % strips,
            (pid // strips) % ctas,
            pid // (strips * ctas),
            D,
            K,
            BH,
            BC,
            PAIRS,
            NS,
        )
    else:
        q = pid - column_programs
        _grad_x_part(
            DY, W, POS, GX, T, inv, q // grad_x_strips, q % grad_x_strips, D, K, GBC, RP
        )


@triton.jit
def _weight_grad_kernel(
    PART,
    GRAD_W,
    ctas,
    pieces,
    part_strides,
    D: tl.constexpr,
    K: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # Each tap's column sum from its CTAs' results (combine_partials), row
    # piece by row piece in order, into the [D, 1, K] gradient. A later
    # launch's pieces are added onto it one at a time, as ATen adds each
    # piece's sum into its output: ((g + s0) + s1) + ..., not g + (s0 + s1).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < D
    for k in tl.static_range(K):
        s = combine_partials(
            PART + k * part_strides[0], ctas, cols, cmask, part_strides, BH, CB, UNROLL
        )
        if ACCUMULATE:
            s = tl.load(GRAD_W + cols * K + k, mask=cmask, other=0.0) + s
        for p in range(1, pieces):
            s = s + combine_partials(
                PART + (p * K + k).to(tl.int64) * part_strides[0],
                ctas,
                cols,
                cmask,
                part_strides,
                BH,
                CB,
                UNROLL,
            )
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
# The backward's column programs take BC channels and pipeline NS row blocks
# through shared memory; its x's-gradient programs take RP rows of GBC.
_BACKWARD = {"BC": 256, "NS": 5, "GBC": 512, "RP": 16, "num_warps": 4}
_FINAL_UNROLL = 4


def forward(
    x_TD: torch.Tensor, weight_DCK: torch.Tensor, positions_T: torch.Tensor
) -> torch.Tensor:
    num_tokens, channels = x_TD.shape
    out = torch.empty_like(x_TD)
    grid = (
        triton.cdiv(num_tokens, _FORWARD["RP"]),
        triton.cdiv(channels, _FORWARD["BC"]),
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


def _piece_runs(
    num_tokens: int, channels: int, device: torch.device
) -> list[tuple[int, int, int, tuple[int, int, int]]]:
    """ATen's row pieces of the ``[T, D * K]`` products as runs of
    consecutive pieces with the same rows and column-sum configuration:
    ``(first row, rows per piece, pieces, (height, ctas, stride))``."""
    runs: list[tuple[int, int, int, tuple[int, int, int]]] = []
    for row0, n in row_pieces(num_tokens, channels * TAPS, element_size=4):
        config = column_sum_config(n, channels * TAPS, device)
        if runs and runs[-1][1] == n and runs[-1][3] == config:
            first, rows, pieces, _ = runs[-1]
            runs[-1] = (first, rows, pieces + 1, config)
        else:
            runs.append((row0, n, 1, config))
    return runs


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
    width = triton.next_power_of_2(channels)
    bc = min(_BACKWARD["BC"], max(2, width))
    gbc = min(_BACKWARD["GBC"], width)
    rp = _BACKWARD["RP"]
    # bf16 channel pairs load as int32 when every row starts 4-byte aligned.
    pairs = (
        channels % 2 == 0 and grad_TD.data_ptr() % 4 == 0 and x_TD.data_ptr() % 4 == 0
    )
    grad_x = torch.empty_like(x_TD)
    grad_weight = torch.empty_like(weight_DCK)
    strips = triton.cdiv(channels, bc)
    grad_x_strips = triton.cdiv(channels, gbc)
    for r, (first, n, pieces, (height, ctas, stride)) in enumerate(
        _piece_runs(num_tokens, channels, device)
    ):
        part = partials(TAPS * pieces, channels, height, ctas, device)
        column_programs = strips * ctas * pieces
        # x's gradient rides along with the first run's column programs.
        grad_x_programs = triton.cdiv(num_tokens, rp) * grad_x_strips if r == 0 else 0
        _backward_kernel[(column_programs + grad_x_programs,)](
            grad_TD,
            x_TD,
            weight_DCK,
            positions_T,
            grad_x,
            part,
            num_tokens,
            first,
            n,
            stride,
            part.stride(),
            inv,
            column_programs,
            strips,
            ctas,
            grad_x_strips,
            BH=height,
            BC=bc,
            PAIRS=pairs,
            NS=_BACKWARD["NS"],
            GBC=gbc,
            RP=rp,
            num_warps=_BACKWARD["num_warps"],
            **common,
        )
        final_cb = min(triton.next_power_of_2(channels), max(1, 32 // height), 128)
        _weight_grad_kernel[(triton.cdiv(channels, final_cb),)](
            part,
            grad_weight,
            ctas,
            pieces,
            part.stride(),
            BH=height,
            CB=final_cb,
            UNROLL=_FINAL_UNROLL,
            ACCUMULATE=r > 0,
            num_warps=max(1, min(16, height * final_cb // 32)),
            **common,
        )
    return grad_x, grad_weight
