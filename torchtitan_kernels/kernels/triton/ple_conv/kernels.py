# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``ple_conv`` that match its native reference bit for bit
on the validated environment below.

Dims: T tokens, C channels, W taps; tap w reads token ``t - shift_w``,
``shift_w = (W - 1 - w) * dilation``.

Native (eager) builds the document starts with ``cummax``, gathers W shifted
copies of ``normed`` (masked to zero before a token's document start, as
fp32), sums ``tap_w * float(weight[:, 0, w])`` into an fp32 ``conv`` (from a
zero tensor, tap 0 first), and returns ``gated + silu(bf16(conv))``. Its
backward runs ``silu_backward``, each tap's multiply backward (an fp32
``grad_conv * float(weight)`` per tap, and the weight's sum over T), the
taps' ``index_put`` scatter-adds into ``normed``'s gradient, and autograd's
adds of the W tap gradients. These kernels reproduce every rounding:

- The tap masks (``source >= document start``) need no scan: the source is
  at or after the start iff it is >= 0 and no position in ``(source, t]`` is
  0. A small kernel writes them as W bits per token.
- Forward: ``conv = (((0 + p0) + p1) + ...)`` with ``p_w = tap_w * w_w`` in
  fp32, ``tap_w = float(normed[max(source, 0)]) * mask`` (a multiply, so a
  masked inf or NaN gives NaN as native's does), then
  ``bf16(float(gated) + float(silu))``. ATen's bf16 silu is
  ``x / (1 + expf(-x))`` with IEEE division; Triton's fast ``exp`` and
  division give the same bf16 for every bf16 x on the target (all 65536
  checked).
- ``grad_conv = bf16((dy * s) * fma(x, 1 - s, 1))``, ``s = 1 / (1 + expf(-x))``
  with CUDA's accurate ``expf`` and IEEE division: ATen's silu_backward as
  compiled (checked on every pair of bf16 ``dy`` and ``x``; the fast ``exp``
  differs on 4116 of the 2^32 pairs).
- ``normed``'s gradient: tap w's ``bf16((grad_conv * w_w) * mask)`` lands on
  row ``max(t - shift_w, 0)``; ``index_put`` adds it to a zero tensor (row 0
  collects every token up to ``shift_w``, in order, rounding to bf16 after
  each), and autograd adds the taps' tensors in bf16, tap W - 1 first.
- The weight's gradient: the exact fp32 products ``grad_conv * tap_w`` summed
  over T in the order of ATen's reduction over dim 0 of a contiguous fp32
  ``[T, C]`` (``kernels/triton/column_sum_order.py``), then bf16, then
  autograd's add of +0 (a tiny negative sum rounds to -0, which it turns
  into +0).

The gated input's gradient is the output gradient; native returns that
tensor, these kernels a copy (a custom op can't return its input).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The column sum's order is a property of ATen's
reduction and the GPU's SM count, and the elementwise roundings of the
compiler ATen is built with; other torch builds or GPUs can change them.
"""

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

# The longest tap reach these kernels take, (W - 1) * dilation tokens.
MAX_REACH = 64
# W bits per token in the mask tensor.
_MAX_TAPS = 8


@triton.jit
def _prep_kernel(
    POSITIONS,
    WEIGHT,
    MASK,
    WEIGHT_WC,
    T,
    num_mask_blocks,
    C: tl.constexpr,
    W: tl.constexpr,
    DILATION: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    # The first programs write the taps' masks, the rest the fp32 weight
    # [W, C] (contiguous per tap).
    block = tl.program_id(0)
    if block < num_mask_blocks:
        # Bit w of token t: tap w's source t - shift_w is >= 0 and no
        # position in (source, t] is 0 (else a document starts after it).
        t = block.to(tl.int64) * BT + tl.arange(0, BT)
        row_mask = t < T
        # The latest zero position among the REACH tokens up to t, or -1.
        last_zero = tl.full([BT], -1, tl.int64)
        for k in tl.static_range((W - 1) * DILATION):
            inside = row_mask & (t - k >= 0)
            p = tl.load(POSITIONS + t - k, mask=inside, other=1)
            last_zero = tl.where(inside & (p == 0) & (last_zero < 0), t - k, last_zero)
        bits = tl.zeros([BT], tl.int32)
        for w in tl.static_range(W):
            source = t - (W - 1 - w) * DILATION
            ok = (source >= 0) & (last_zero <= source)
            bits = bits | (ok.to(tl.int32) << w)
        tl.store(MASK + t, bits.to(tl.uint8), mask=row_mask)
    else:
        cols = (block - num_mask_blocks) * BC + tl.arange(0, BC)
        for w in tl.static_range(W):
            weight = tl.load(WEIGHT + cols * W + w, mask=cols < C, other=0.0)
            tl.store(WEIGHT_WC + w * C + cols, weight.to(tl.float32), mask=cols < C)


@triton.jit
def _keep(bits, w: tl.constexpr):
    # 1.0 where tap w reads its source (bit w of the token's mask), else 0.0.
    return ((bits >> w) & 1).to(tl.float32)


@triton.jit
def _put(ring, x, u: tl.constexpr, R: tl.constexpr):
    # ring with slot u replaced by x
    new = ()
    for k in tl.static_range(R):
        if k == u:
            new = new + (x,)
        else:
            new = new + (ring[k],)
    return new


@triton.jit
def _history(NORMED, t0, cols, cmask, C: tl.constexpr, R: tl.constexpr):
    # Ring slot k: row t0 - R + k of normed as fp32, clamped at 0 as
    # native's gather; slot 0 (row t0 - R) is written before it is read.
    ring = (tl.zeros(cols.shape, tl.float32),)
    for k in tl.static_range(1, R):
        row = tl.maximum(t0 - R + k, 0)
        x = tl.load(NORMED + row * C + cols, mask=cmask, other=0.0)
        ring = ring + (x.to(tl.float32),)
    return ring


@triton.jit
def _weights(WEIGHT_WC, cols, cmask, C: tl.constexpr, W: tl.constexpr):
    # Each tap's fp32 weight [BC].
    ws = ()
    for w in tl.static_range(W):
        ws = ws + (tl.load(WEIGHT_WC + w * C + cols, mask=cmask, other=0.0),)
    return ws


@triton.jit
def _conv_row(ring, bits, ws, u: tl.constexpr, W: tl.constexpr, DILATION: tl.constexpr):
    # fp32 conv of the row in ring slot u: ((0 + p0) + p1) + ..., with
    # p_w = (row[t - shift_w] * mask_w) * weight_w; rows with every tap on
    # (most) skip the masks.
    R: tl.constexpr = (W - 1) * DILATION + 1
    if bits == (1 << W) - 1:
        for w in tl.static_range(W):
            p = ring[(u - (W - 1 - w) * DILATION) % R] * ws[w]
            if w == 0:
                conv = p + 0.0
            else:
                conv = conv + p
    else:
        for w in tl.static_range(W):
            p = ring[(u - (W - 1 - w) * DILATION) % R] * _keep(bits, w)
            p = p * ws[w]
            if w == 0:
                conv = p + 0.0
            else:
                conv = conv + p
    return conv


@triton.jit
def _row(PTR, row, cols, cmask, T, C: tl.constexpr):
    # Row `row` of a [T, C] tensor as loaded (zeros outside [0, T)).
    inside = (row >= 0) & (row < T)
    return tl.load(PTR + row * C + cols, mask=cmask & inside, other=0.0)


@triton.jit
def _bit(MASK, row, T):
    # Token `row`'s mask (0 outside [0, T)).
    return tl.load(MASK + row, mask=(row >= 0) & (row < T), other=0).to(tl.int32)


@triton.jit
def _rows(PTR, t, step, cols, cmask, T, C: tl.constexpr, R: tl.constexpr):
    # Rows t, t + step, .., t + (R - 1) * step.
    rows = ()
    for u in tl.static_range(R):
        rows = rows + (_row(PTR, t + u * step, cols, cmask, T, C),)
    return rows


@triton.jit
def _bits(MASK, t, step, T, R: tl.constexpr):
    # The masks of tokens t, t + step, .., t + (R - 1) * step.
    bits = ()
    for u in tl.static_range(R):
        bits = bits + (_bit(MASK, t + u * step, T),)
    return bits


@triton.jit
def _forward_kernel(
    GATED,
    NORMED,
    WEIGHT_WC,
    MASK,
    OUT,
    T,
    blocks,
    C: tl.constexpr,
    W: tl.constexpr,
    DILATION: tl.constexpr,
    BC: tl.constexpr,
):
    # Rows [t0, t0 + blocks * R) of a strip of BC columns, in order, with
    # the last R rows of normed (fp32) in a ring: ring slot (t - t0) % R
    # holds row t.
    R: tl.constexpr = (W - 1) * DILATION + 1
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = cols < C
    t0 = tl.program_id(0).to(tl.int64) * blocks * R
    ws = _weights(WEIGHT_WC, cols, cmask, C, W)
    ring = _history(NORMED, t0, cols, cmask, C, R)
    # The inputs are loaded R rows ahead: slot u holds row t0 + j * R + u,
    # reloaded with the row R later once read.
    xs = _rows(NORMED, t0, 1, cols, cmask, T, C, R)
    gs = _rows(GATED, t0, 1, cols, cmask, T, C, R)
    bs = _bits(MASK, t0, 1, T, R)
    for j in range(0, blocks):
        for u in tl.static_range(R):
            t = t0 + j * R + u
            x = xs[u]
            gated = gs[u]
            bits = bs[u]
            xs = _put(xs, _row(NORMED, t + R, cols, cmask, T, C), u, R)
            gs = _put(gs, _row(GATED, t + R, cols, cmask, T, C), u, R)
            bs = _put(bs, _bit(MASK, t + R, T), u, R)
            ring = _put(ring, x.to(tl.float32), u, R)
            conv = _conv_row(ring, bits, ws, u, W, DILATION)
            x = conv.to(tl.bfloat16).to(tl.float32)
            # ATen's silu, x / (1 + expf(-x)): the fast exp and division
            # give the same bf16 for every bf16 x on the target.
            silu = (x / (1.0 + tl.exp(-x))).to(tl.bfloat16).to(tl.float32)
            out = (gated.to(tl.float32) + silu).to(tl.bfloat16)
            tl.store(OUT + t * C + cols, out, mask=cmask & (t < T))


@triton.jit
def _grad_conv_kernel(
    GRAD,
    NORMED,
    WEIGHT_WC,
    MASK,
    GRAD_CONV,
    GRAD_GATED,
    T,
    blocks,
    C: tl.constexpr,
    W: tl.constexpr,
    DILATION: tl.constexpr,
    BC: tl.constexpr,
):
    # silu_backward of the recomputed bf16 conv (rows and loads as the
    # forward's), and a copy of the output gradient for gated's.
    R: tl.constexpr = (W - 1) * DILATION + 1
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = cols < C
    t0 = tl.program_id(0).to(tl.int64) * blocks * R
    ws = _weights(WEIGHT_WC, cols, cmask, C, W)
    ring = _history(NORMED, t0, cols, cmask, C, R)
    xs = _rows(NORMED, t0, 1, cols, cmask, T, C, R)
    gs = _rows(GRAD, t0, 1, cols, cmask, T, C, R)
    bs = _bits(MASK, t0, 1, T, R)
    for j in range(0, blocks):
        for u in tl.static_range(R):
            t = t0 + j * R + u
            x = xs[u]
            grad = gs[u]
            bits = bs[u]
            xs = _put(xs, _row(NORMED, t + R, cols, cmask, T, C), u, R)
            gs = _put(gs, _row(GRAD, t + R, cols, cmask, T, C), u, R)
            bs = _put(bs, _bit(MASK, t + R, T), u, R)
            vmask = cmask & (t < T)
            ring = _put(ring, x.to(tl.float32), u, R)
            conv = _conv_row(ring, bits, ws, u, W, DILATION)
            x = conv.to(tl.bfloat16).to(tl.float32)
            tl.store(GRAD_GATED + t * C + cols, grad, mask=vmask)
            # ATen's silu_backward as compiled: accurate expf and IEEE
            # division (the fast exp differs on some bf16 pairs), the last
            # factor's add contracted.
            s = tl.math.div_rn(
                tl.full([BC], 1.0, tl.float32), 1.0 + tl.extra.cuda.libdevice.exp(-x)
            )
            grad_conv = (grad.to(tl.float32) * s) * tl.fma(x, 1.0 - s, 1.0)
            tl.store(GRAD_CONV + t * C + cols, grad_conv.to(tl.bfloat16), mask=vmask)


@triton.jit
def _normed_grad_row(
    ring,
    bit_ring,
    ws,
    s,
    T,
    u: tl.constexpr,
    W: tl.constexpr,
    DILATION: tl.constexpr,
):
    # normed's gradient at row s (fp32 of its bf16), from the grad_conv rows
    # and masks of tokens s .. s + R - 1 in the rings: tap w's term
    # bf16((grad_conv[s + shift_w] * weight_w) * mask_w), the first added to
    # +0, the rest added in bf16. Rows whose taps all read them (most) skip
    # the masks.
    R: tl.constexpr = (W - 1) * DILATION + 1
    all_on = s + (W - 1) * DILATION < T
    for w in tl.static_range(W):
        bits = bit_ring[(u - (W - 1 - w) * DILATION) % R]
        all_on = all_on & (((bits >> w) & 1) != 0)
    if all_on:
        for w in tl.static_range(W - 1, -1, -1):
            term = ring[(u - (W - 1 - w) * DILATION) % R] * ws[w]
            term = term.to(tl.bfloat16).to(tl.float32)
            if w == W - 1:
                grad_normed = (term + 0.0).to(tl.bfloat16).to(tl.float32)
            else:
                grad_normed = (grad_normed + term).to(tl.bfloat16).to(tl.float32)
    else:
        for w in tl.static_range(W - 1, -1, -1):
            # (grad_conv * weight) * mask, in native's order: an overflowing
            # product times 0 is NaN; no term from a token past T
            term = ring[(u - (W - 1 - w) * DILATION) % R] * ws[w]
            term = term * _keep(bit_ring[(u - (W - 1 - w) * DILATION) % R], w)
            term = term.to(tl.bfloat16).to(tl.float32)
            term = tl.where(s + (W - 1 - w) * DILATION < T, term, 0.0)
            if w == W - 1:
                grad_normed = (term + 0.0).to(tl.bfloat16).to(tl.float32)
            else:
                grad_normed = (grad_normed + term).to(tl.bfloat16).to(tl.float32)
    return grad_normed


@triton.jit
def _grad_normed_kernel(
    GRAD_CONV,
    WEIGHT_WC,
    MASK,
    GRAD_NORMED,
    T,
    blocks,
    C: tl.constexpr,
    W: tl.constexpr,
    DILATION: tl.constexpr,
    BC: tl.constexpr,
):
    # Rows s >= 1 (row 0 is the tail kernel's), from the last down, with the
    # next R rows of grad_conv (fp32) and their masks in rings: tap w's
    # gradient from token s + shift_w (none past T), bf16((grad_conv *
    # weight_w) * mask_w), added to a zero tensor, then the taps' tensors
    # added in bf16 from tap W - 1. The inputs are loaded R rows ahead.
    R: tl.constexpr = (W - 1) * DILATION + 1
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    cmask = cols < C
    # ring slot (t_hi - t) % R holds row t
    t_hi = (tl.program_id(0).to(tl.int64) + 1) * blocks * R - 1
    ws = _weights(WEIGHT_WC, cols, cmask, C, W)
    # slot k: row t_hi + R - k (zeros past T); slot 0 is written before it
    # is read
    later_rows = _rows(GRAD_CONV, t_hi + R, -1, cols, cmask, T, C, R)
    later_bits = _bits(MASK, t_hi + R, -1, T, R)
    ring = (tl.zeros([BC], tl.float32),)
    bit_ring = (later_bits[0],)
    for k in tl.static_range(1, R):
        ring = ring + (later_rows[k].to(tl.float32),)
        bit_ring = bit_ring + (later_bits[k],)
    gs = _rows(GRAD_CONV, t_hi, -1, cols, cmask, T, C, R)
    bs = _bits(MASK, t_hi, -1, T, R)
    for j in range(0, blocks):
        for u in tl.static_range(R):
            s = t_hi - j * R - u
            g = gs[u]
            bits = bs[u]
            gs = _put(gs, _row(GRAD_CONV, s - R, cols, cmask, T, C), u, R)
            bs = _put(bs, _bit(MASK, s - R, T), u, R)
            ring = _put(ring, g.to(tl.float32), u, R)
            bit_ring = _put(bit_ring, bits, u, R)
            grad_normed = _normed_grad_row(ring, bit_ring, ws, s, T, u, W, DILATION)
            tl.store(
                GRAD_NORMED + s * C + cols,
                grad_normed.to(tl.bfloat16),
                mask=cmask & (s < T) & (s > 0),
            )


@triton.jit
def _column_kernel(
    GRAD_CONV,
    NORMED,
    MASK,
    PART,
    row0,
    n,
    stride,
    ctas_per_warp,
    C: tl.constexpr,
    W: tl.constexpr,
    DILATION: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's column sum over the n rows from row0 of each tap's
    # fp32 product grad_conv * tap_w (column_sum_order's order): warp y sums
    # rows y + z * BH + (4 j + i) * stride into accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < C
    start = tl.arange(0, BH) + z * BH
    # acc[w * 4 + i]: tap w's accumulator i
    acc = ()
    for _ in tl.static_range(4 * W):
        acc = acc + (tl.zeros([BH, CB], tl.float32),)
    for j in range(0, tl.cdiv(n, 4 * stride)):
        # products[i * W + w]
        products = ()
        for i in tl.static_range(4):
            r = start + (4 * j + i) * stride
            rows = (row0 + r).to(tl.int64)[:, None]
            row_mask = (r < n)[:, None]
            mask = row_mask & cmask[None, :]
            g = tl.load(GRAD_CONV + rows * C + cols[None, :], mask=mask, other=0.0)
            g = g.to(tl.float32)
            bits = tl.load(MASK + rows, mask=row_mask, other=0).to(tl.int32)
            for w in tl.static_range(W):
                source = tl.maximum(rows - (W - 1 - w) * DILATION, 0)
                tap = tl.load(
                    NORMED + source * C + cols[None, :], mask=mask, other=0.0
                ).to(tl.float32)
                products = products + (g * (tap * _keep(bits, w)),)
        new_acc = ()
        for w in tl.static_range(W):
            for i in tl.static_range(4):
                new_acc = new_acc + (acc[w * 4 + i] + products[i * W + w],)
        acc = new_acc
    for w in tl.static_range(W):
        store_partials(
            PART + w * C * BH * ctas_per_warp,
            acc[w * 4],
            acc[w * 4 + 1],
            acc[w * 4 + 2],
            acc[w * 4 + 3],
            z,
            cols,
            cmask,
            C,
            ctas_per_warp,
            BH,
            CB,
        )


@triton.jit
def _tail_kernel(
    SUM,
    GRAD_WEIGHT,
    GRAD_CONV,
    WEIGHT_WC,
    MASK,
    GRAD_NORMED,
    T,
    C: tl.constexpr,
    W: tl.constexpr,
    DILATION: tl.constexpr,
    CB: tl.constexpr,
):
    # The weight's gradient, the bf16 of each tap's column sum (SUM [W, C]),
    # plus +0 as autograd adds the taps' zero-filled gradients (a tiny
    # negative sum rounds to a bf16 -0, which that turns into +0). And
    # normed's gradient at row 0, where index_put adds tap w's tokens
    # 0 .. shift_w in order, rounding to bf16 after each.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    for w in tl.static_range(W):
        total = tl.load(SUM + w * C + cols, mask=cmask, other=0.0)
        grad = (total.to(tl.bfloat16).to(tl.float32) + 0.0).to(tl.bfloat16)
        tl.store(GRAD_WEIGHT + cols * W + w, grad, mask=cmask)
    for w in tl.static_range(W - 1, -1, -1):
        weight = tl.load(WEIGHT_WC + w * C + cols, mask=cmask, other=0.0)
        tap = tl.zeros([CB], tl.float32)
        for t in tl.static_range((W - 1 - w) * DILATION + 1):
            valid = t < T
            bits = tl.load(MASK + t, mask=valid, other=0).to(tl.int32)
            g = tl.load(GRAD_CONV + t * C + cols, mask=cmask & valid, other=0.0)
            c = (g.to(tl.float32) * weight) * _keep(bits, w)
            c = c.to(tl.bfloat16).to(tl.float32)
            tap = tl.where(valid, (tap + c).to(tl.bfloat16).to(tl.float32), tap)
        if w == W - 1:
            grad_normed = tap
        else:
            grad_normed = (grad_normed + tap).to(tl.bfloat16).to(tl.float32)
    tl.store(GRAD_NORMED + cols, grad_normed.to(tl.bfloat16), mask=cmask)


def covers(
    gated_TC: torch.Tensor,
    normed_TC: torch.Tensor,
    document_positions_T: torch.Tensor,
    conv_weight_C1W: torch.Tensor,
    dilation: int,
) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 gated and normed
    ``[T, C]`` (T >= 1, C a multiple of 4), contiguous int64 positions
    ``[T]``, a contiguous bf16 weight ``[C, 1, W]`` (1 <= W <= 8), and
    dilation >= 1 with ``(W - 1) * dilation <= MAX_REACH``."""
    if gated_TC.dim() != 2 or conv_weight_C1W.dim() != 3:
        return False
    num_tokens, channels = gated_TC.shape
    width = conv_weight_C1W.shape[-1]
    return (
        gated_TC.dtype == normed_TC.dtype == conv_weight_C1W.dtype == torch.bfloat16
        and normed_TC.shape == gated_TC.shape
        and document_positions_T.dtype == torch.int64
        and document_positions_T.shape == (num_tokens,)
        and conv_weight_C1W.shape[:2] == (channels, 1)
        and num_tokens >= 1
        and channels % 4 == 0
        and 1 <= width <= _MAX_TAPS
        and dilation >= 1
        and (width - 1) * dilation <= MAX_REACH
        and gated_TC.is_contiguous()
        and normed_TC.is_contiguous()
        and document_positions_T.is_contiguous()
        and conv_weight_C1W.is_contiguous()
    )


# Launch shapes and register caps (the best of a sweep at 16k tokens); the
# arithmetic order doesn't depend on them.
_ROWS = dict(BC=512, num_warps=4, maxnreg=128)
_COLUMNS = dict(CB=128, num_warps=4, maxnreg=128)
_PREP = dict(BT=256, BC=512)
_TAIL_CB = 512
# The row kernels take up to this many blocks of R rows per program, fewer
# when that leaves under 4 programs per SM.
_MAX_BLOCKS = 8


def _row_launch(
    num_tokens: int, channels: int, reach: int, device: torch.device
) -> tuple[tuple[int, int], int]:
    """The row kernels' grid and blocks of ``reach + 1`` rows per program."""
    rows = reach + 1
    column_blocks = triton.cdiv(channels, _ROWS["BC"])
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    row_programs = max(1, 4 * sms // column_blocks)
    blocks = max(1, min(_MAX_BLOCKS, triton.cdiv(num_tokens, row_programs * rows)))
    return (triton.cdiv(num_tokens, blocks * rows), column_blocks), blocks


def forward(
    gated_TC: torch.Tensor,
    normed_TC: torch.Tensor,
    document_positions_T: torch.Tensor,
    conv_weight_C1W: torch.Tensor,
    *,
    dilation: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(out_TC, mask_T, weight_WC)``: the output, then the taps' masks (bit
    w of ``mask_T[t]``: tap w reads its source) and the fp32 weight
    ``[W, C]``, which ``backward`` takes."""
    num_tokens, channels = gated_TC.shape
    width = conv_weight_C1W.shape[-1]
    device = gated_TC.device
    mask = torch.empty(num_tokens, device=device, dtype=torch.uint8)
    weight_wc = torch.empty(width, channels, device=device, dtype=torch.float32)
    num_mask_blocks = triton.cdiv(num_tokens, _PREP["BT"])
    _prep_kernel[(num_mask_blocks + triton.cdiv(channels, _PREP["BC"]),)](
        document_positions_T,
        conv_weight_C1W,
        mask,
        weight_wc,
        num_tokens,
        num_mask_blocks,
        C=channels,
        W=width,
        DILATION=dilation,
        BT=_PREP["BT"],
        BC=_PREP["BC"],
    )
    out = torch.empty_like(gated_TC)
    grid, blocks = _row_launch(num_tokens, channels, (width - 1) * dilation, device)
    _forward_kernel[grid](
        gated_TC,
        normed_TC,
        weight_wc,
        mask,
        out,
        num_tokens,
        blocks,
        C=channels,
        W=width,
        DILATION=dilation,
        enable_fp_fusion=False,
        **_ROWS,
    )
    return out, mask, weight_wc


def backward(
    grad_TC: torch.Tensor,
    normed_TC: torch.Tensor,
    mask_T: torch.Tensor,
    weight_WC: torch.Tensor,
    *,
    dilation: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(grad_gated_TC, grad_normed_TC, grad_weight_C1W)`` from a contiguous
    output gradient."""
    num_tokens, channels = normed_TC.shape
    width = weight_WC.shape[0]
    device = normed_TC.device
    common = dict(C=channels, W=width, DILATION=dilation, enable_fp_fusion=False)
    grid, blocks = _row_launch(num_tokens, channels, (width - 1) * dilation, device)
    grad_conv = torch.empty_like(normed_TC)
    grad_gated = torch.empty_like(grad_TC)
    _grad_conv_kernel[grid](
        grad_TC,
        normed_TC,
        weight_WC,
        mask_T,
        grad_conv,
        grad_gated,
        num_tokens,
        blocks,
        **common,
        **_ROWS,
    )
    grad_normed = torch.empty_like(normed_TC)
    _grad_normed_kernel[grid](
        grad_conv,
        weight_WC,
        mask_T,
        grad_normed,
        num_tokens,
        blocks,
        **common,
        **_ROWS,
    )
    column_sum = torch.empty(width, channels, device=device, dtype=torch.float32)
    cb = _COLUMNS["CB"]
    for k, (row0, n) in enumerate(row_pieces(num_tokens, channels, element_size=4)):
        height, ctas, stride = column_sum_config(n, channels, device)
        part = partials(width, channels, height, ctas, device)
        _column_kernel[(triton.cdiv(channels, cb), ctas)](
            grad_conv,
            normed_TC,
            mask_T,
            part,
            row0,
            n,
            stride,
            part.shape[-1],
            BH=height,
            **common,
            **_COLUMNS,
        )
        combine(part, column_sum, ctas, accumulate=k > 0)
    grad_weight = torch.empty(channels, 1, width, device=device, dtype=torch.bfloat16)
    _tail_kernel[(triton.cdiv(channels, _TAIL_CB),)](
        column_sum,
        grad_weight,
        grad_conv,
        weight_WC,
        mask_T,
        grad_normed,
        num_tokens,
        CB=_TAIL_CB,
        **common,
    )
    return grad_gated, grad_normed, grad_weight
