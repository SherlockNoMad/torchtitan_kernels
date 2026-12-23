# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``inkling2_message_gate_input`` that match its native
reference bit for bit on the validated environment below.

Native (eager) runs one ATen kernel per op in fp32, for each input ``x``
(``x_TD``, then ``message_TD``): ``fl(x * x)``, a mean over D (ATen's row
sum of that contiguous ``[T, D]`` times its mean factor), ``+ eps``,
``rsqrt``, ``x * rstd``; then the concatenation and one cast to ``dtype``.
Its autograd runs the same ops' backward formulas, one kernel each, per
input, with ``g`` the output gradient's half (cast to fp32):

- ``gr`` = ATen's row sum of the contiguous ``fl(g * x)`` (the mul's
  ``sum_to_size`` onto rstd), then rsqrt's
  ``fl(fl(-0.5 * gr) * fl(fl(rstd * rstd) * rstd))`` and the mean's
  ``c = fl(. * fl(1 / D))`` (ATen divides by a scalar with its reciprocal);
- the mul's gradient ``fl(g * rstd)``, then the pow's ``fl(c * fl(2 * x))``:
  two terms that autograd adds, in that order, to what the input's other
  uses passed before (the message gate's combine reads both inputs, and a
  sliding-window layer's q, k and v gates share one ``x_TD``).

Both row sums add as ``kernels/triton/row_sum_order.py`` describes: L lanes
per row (32 from 16 rows at the models' D; with fewer rows ATen widens a row
to 64 to 512 lanes), lane l adds the 16-byte vectors l, l + L, ... into 4
accumulators from +0, then ``((a0 + a1) + a2) + a3`` and a halving tree over
the L lanes (``row_sum_order.tree``).

These kernels, one program per block of rows of one input (``x_TD`` or
``message_TD``, alternating): the forward adds the rows' squares in
that order, keeps each row's rstd for the backward, then writes its half of
the output from a second read of the rows. The backward adds ``fl(g * x)``
the same way, then writes the input gradient's two terms from a second read,
as two tensors: the op takes each input twice, the second time as a view
(``__init__.py``), so autograd adds them as it adds native's. One summed
gradient, ``fl(fl(g * rstd) + fl(c * fl(2 * x)))``, rounds as native only for
an input with no other use. The first read keeps the rows in L2
(``evict_last``), the second evicts them, and the forward's output streams
past (``.cs``).

Autograd adds the backward's terms right after it, in ATen elementwise adds
that read them from the first row up: ``x_TD``'s product term and then
``message_TD``'s onto the inputs' other gradients, then ``message_TD``'s
square term and last ``x_TD``'s (with no other use: ``message_TD``'s two
terms, then ``x_TD``'s). So up to 16384 rows the backward writes its row
blocks from the last to the first and leaves the first 4096 rows' terms in
L2 for the adds, all but ``x_TD``'s square term, which streams past as the
other rows' terms do. With more rows it runs in row order and streams every
term past.

No op contracts into an fma (``enable_fp_fusion=False``); rsqrt is
libdevice's, as ATen's, compiled without flushing denormals
(``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. The sums' order belongs to ATen's
reduction; other torch builds or GPUs can change it.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, tree

_VEC = 4  # fp32 values per 16-byte vector of ATen's row sums
_MAX_THREADS = 512  # ATen's reduction block, at most
# Launch shapes, tuned on GB300 at D = 2304; they don't change the bits.
# (rows per program, warps, reduction chunks unrolled, columns per step of the
# second pass) by lanes per row.
_FORWARD_LAUNCH = {32: (1, 4, 2, 512)}
_BACKWARD_LAUNCH = {32: (2, 4, 2, 1024)}
_WIDE_LAUNCH = (1, 4, 1, 512)  # fewer than 16 rows: one row of 64 to 512 lanes
# Up to _L2_MAX_ROWS rows, the backward leaves its terms of the first
# _L2_ROWS rows in L2 for autograd's adds (about 110 MB at D = 2304). With
# more rows that saves under 1%, and right after GEMMs it ran 1% to 2%
# slower at 65536 rows, so there the backward keeps the row order and
# streams every term past.
_L2_ROWS = 4096
_L2_MAX_ROWS = 16384
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_lanes(num_rows: int, dim: int) -> int | None:
    """Lanes per row of ATen's sum over D of a contiguous fp32 ``[num_rows,
    dim]`` (Reduce.cuh's setReduceConfig, vectorized along the row), or None
    for a layout these kernels don't model: D not a multiple of 4 from 128,
    or a row split across warps."""
    if dim % _VEC or dim < 128 or num_rows < 1:
        return None
    vectors = dim // _VEC
    d0 = _last_pow2(vectors) if vectors < _MAX_THREADS else _MAX_THREADS
    d1 = _last_pow2(num_rows) if num_rows < _MAX_THREADS else _MAX_THREADS
    width = min(d0, 32)
    height = min(d1, _MAX_THREADS // width)
    width = min(d0, _MAX_THREADS // height)
    if -(-dim // width) >= min(height * 16, 256):
        return None
    return width


@triton.jit
def _row_sum(acc, BM: tl.constexpr, L: tl.constexpr):
    # [BM, 4 L] accumulators -> [BM] row sums in ATen's order
    return tree(lane_chain(acc, BM, L, 4), BM, L)


@triton.jit
def _half(X, M, stride_x, stride_m, D: tl.constexpr):
    # Program p takes rows [BM * (p // 2), BM * (p // 2 + 1)) of input p % 2:
    # x_TD (0) or message_TD (1). Its pointer, row stride, and column offset
    # in the [T, 2 D] output.
    half = tl.program_id(0) % 2
    if half == 0:
        P = X
        stride = stride_x
    else:
        P = M
        stride = stride_m
    return P, stride, half * D


@triton.jit
def _forward_kernel(
    X,
    M,
    OUT,
    RSTD,
    T,
    stride_x,
    stride_m,
    factor,
    eps,
    D: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    U: tl.constexpr,
    OB: tl.constexpr,
):
    # The squares of the program's rows (see _half) added in ATen's row order,
    # the rstd, then the output half from a second read.
    P, stride, col0 = _half(X, M, stride_x, stride_m, D)
    rows = tl.program_id(0) // 2 * BM + tl.arange(0, BM)
    rmask = rows < T
    r64 = rows.to(tl.int64)
    p_row = (r64 * stride)[:, None]
    STEP: tl.constexpr = 4 * L
    step = tl.arange(0, STEP)[None, :]
    acc = tl.zeros([BM, STEP], tl.float32)
    # columns past D load 0, which leaves an accumulator unchanged
    for k in range(0, tl.cdiv(D, STEP * U)):
        for u in tl.static_range(U):
            cols = (k * U + u) * STEP + step
            mask = rmask[:, None] & (cols < D)
            x = tl.load(
                P + p_row + cols,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            )
            acc += x * x
    rstd = libdevice.rsqrt(_row_sum(acc, BM, L) * factor + eps)
    tl.store(RSTD + tl.program_id(0) % 2 * T + r64, rstd, mask=rmask)
    rstd = rstd[:, None]
    out_row = (r64 * (2 * D) + col0)[:, None]
    block = tl.arange(0, OB)[None, :]
    for k in range(0, tl.cdiv(D, OB)):
        cols = k * OB + block
        mask = rmask[:, None] & (cols < D)
        x = tl.load(
            P + p_row + cols,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        tl.store(
            OUT + out_row + cols,
            (x * rstd).to(OUT.dtype.element_ty),
            mask=mask,
            cache_modifier=".cs",
        )


@triton.jit
def _backward_kernel(
    G,
    X,
    M,
    RSTD,
    GX_MUL,
    GX_SQUARE,
    GM_MUL,
    GM_SQUARE,
    T,
    stride_x,
    stride_m,
    inv_d,
    l2_rows,
    D: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    U: tl.constexpr,
    OB: tl.constexpr,
    L2: tl.constexpr,
):
    # fl(g * x) of the program's rows (see _half) added in ATen's row order,
    # the coefficient c, then the input gradient's two terms from a second
    # read. With L2 the row blocks go from the last to the first: autograd's
    # adds after the kernel read the terms from the first row up, and find
    # the rows written last (below l2_rows) in L2.
    P, stride, col0 = _half(X, M, stride_x, stride_m, D)
    if tl.program_id(0) % 2 == 0:
        G_MUL = GX_MUL
        G_SQUARE = GX_SQUARE
    else:
        G_MUL = GM_MUL
        G_SQUARE = GM_SQUARE
    if L2:
        row0 = (tl.cdiv(T, BM) - 1 - tl.program_id(0) // 2) * BM
    else:
        row0 = tl.program_id(0) // 2 * BM
    rows = row0 + tl.arange(0, BM)
    rmask = rows < T
    r64 = rows.to(tl.int64)
    p_row = (r64 * stride)[:, None]
    g_row = (r64 * (2 * D) + col0)[:, None]
    STEP: tl.constexpr = 4 * L
    step = tl.arange(0, STEP)[None, :]
    acc = tl.zeros([BM, STEP], tl.float32)
    for k in range(0, tl.cdiv(D, STEP * U)):
        for u in tl.static_range(U):
            cols = (k * U + u) * STEP + step
            mask = rmask[:, None] & (cols < D)
            g = tl.load(
                G + g_row + cols, mask=mask, other=0.0, eviction_policy="evict_last"
            )
            x = tl.load(
                P + p_row + cols, mask=mask, other=0.0, eviction_policy="evict_last"
            )
            acc += g.to(tl.float32) * x
    rstd = tl.load(RSTD + tl.program_id(0) % 2 * T + r64, mask=rmask, other=0.0)
    c = ((_row_sum(acc, BM, L) * -0.5) * ((rstd * rstd) * rstd)) * inv_d
    rstd = rstd[:, None]
    c = c[:, None]
    grad_row = (r64 * D)[:, None]
    block = tl.arange(0, OB)[None, :]
    for k in range(0, tl.cdiv(D, OB)):
        cols = k * OB + block
        mask = rmask[:, None] & (cols < D)
        g = tl.load(
            G + g_row + cols, mask=mask, other=0.0, eviction_policy="evict_first"
        )
        x = tl.load(
            P + p_row + cols, mask=mask, other=0.0, eviction_policy="evict_first"
        )
        # Below l2_rows every term but x_TD's square term, which autograd
        # reads last (see the module docstring), stays in L2; the rest
        # streams past.
        if L2 and row0 < l2_rows:
            tl.store(G_MUL + grad_row + cols, g.to(tl.float32) * rstd, mask=mask)
        else:
            tl.store(
                G_MUL + grad_row + cols,
                g.to(tl.float32) * rstd,
                mask=mask,
                cache_modifier=".cs",
            )
        if L2 and row0 < l2_rows and tl.program_id(0) % 2 == 1:
            tl.store(G_SQUARE + grad_row + cols, c * (x * 2.0), mask=mask)
        else:
            tl.store(
                G_SQUARE + grad_row + cols,
                c * (x * 2.0),
                mask=mask,
                cache_modifier=".cs",
            )


def covers(x_TD, message_TD, *, eps: float, dtype: torch.dtype) -> bool:
    """Whether these kernels take the inputs: fp32 ``x_TD`` and
    ``message_TD`` [T, D] on CUDA with unit stride over D (rows at any
    stride), D a multiple of 4 from 128 up to where ATen splits a row across
    warps (8160 from 16 rows, 7680 at one row), and ``dtype`` bf16 or fp32."""
    return (
        x_TD.dtype == torch.float32
        and message_TD.dtype == torch.float32
        and x_TD.is_cuda
        and message_TD.device == x_TD.device
        and x_TD.dim() == 2
        and message_TD.shape == x_TD.shape
        and x_TD.stride(1) == 1
        and message_TD.stride(1) == 1
        and dtype in (torch.bfloat16, torch.float32)
        and row_lanes(*x_TD.shape) is not None
    )


def _launch(lanes: int, d: int, launch: dict) -> dict:
    rows, warps, unroll, out_block = launch.get(lanes, _WIDE_LAUNCH)
    steps = triton.cdiv(d, 4 * lanes)
    while steps % unroll:
        unroll //= 2
    return dict(
        D=d, L=lanes, BM=rows, U=unroll, OB=out_block, num_warps=warps, **_OPTIONS
    )


def forward(x_TD, message_TD, *, eps: float, dtype: torch.dtype):
    """``(out_TG, rstd_2T)``: the output ``[T, 2 D]`` and each row's rstd,
    ``x_TD``'s then ``message_TD``'s."""
    t, d = x_TD.shape
    out = torch.empty(t, 2 * d, device=x_TD.device, dtype=dtype)
    rstd = torch.empty(2, t, device=x_TD.device, dtype=torch.float32)
    config = _launch(row_lanes(t, d), d, _FORWARD_LAUNCH)
    # One program per block of rows of each input, the two inputs' interleaved.
    _forward_kernel[(2 * triton.cdiv(t, config["BM"]),)](
        x_TD,
        message_TD,
        out,
        rstd,
        t,
        x_TD.stride(0),
        message_TD.stride(0),
        row_sum_order.mean_factor(t, d),
        eps,
        **config,
    )
    return out, rstd


def backward(grad_TG, x_TD, message_TD, rstd_2T):
    """``(grad_x_mul, grad_x_square, grad_message_mul, grad_message_square)``,
    each input's gradient as native's two terms (``fl(g * rstd)`` and
    ``fl(c * fl(2 * x))``), from the contiguous output gradient ``grad_TG``."""
    t, d = x_TD.shape
    grads = [
        torch.empty(t, d, device=x_TD.device, dtype=torch.float32) for _ in range(4)
    ]
    config = _launch(row_lanes(t, d), d, _BACKWARD_LAUNCH)
    _backward_kernel[(2 * triton.cdiv(t, config["BM"]),)](
        grad_TG,
        x_TD,
        message_TD,
        rstd_2T,
        *grads,
        t,
        x_TD.stride(0),
        message_TD.stride(0),
        float(np.float32(1) / np.float32(d)),
        _L2_ROWS,
        L2=t <= _L2_MAX_ROWS,
        **config,
    )
    return grads
