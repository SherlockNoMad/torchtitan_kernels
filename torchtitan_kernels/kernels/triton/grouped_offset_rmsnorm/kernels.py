# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``grouped_offset_rmsnorm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) copies ``x_TC`` [T, S * D] to fp32, runs torch's native
CuTe-DSL RMSNorm (torch._native) over each group of D channels without a
weight, multiplies by ``1 + weight.float()`` and casts back to bf16. Backward
casts the gradient to fp32, forms ``grad_normed = grad * (1 + weight)`` and
``grad_weight = bf16((grad * normed).sum_to_size(weight))`` (ATen's reduction
over rows), runs the norm's input gradient and casts it to bf16. These kernels
do the casts, the elementwise work and the norm in one pass per direction, and
the weight gradient's sum in a second backward pass, and reproduce both orders
exactly. Each norm row is one group (T * S rows of D), in the norm's order
(``kernels/triton/rmsnorm_order.py``, 4 fp32 per vector):

- the fma chains run over (x, x) forward and (x * rstd, grad_normed) backward;
- forward ``out = bf16((x * rstd) * (1 + weight))``; backward
  ``mean = div.rn(s, D)`` and
  ``grad_x = bf16(fma(-(x * rstd), mean, grad_normed) * rstd)`` (the norm
  folds that multiply into the subtraction when it has no weight);
- the weight gradient adds the fp32 product ``grad * (x * rstd)`` over T in
  the order of ATen's reduction over dim 0 of a contiguous ``[T, C]``
  (``kernels/triton/column_sum_order.py``), recomputing the product instead
  of storing it.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with, the
weight gradient's of ATen's reduction and the GPU's SM count; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
)

_VEC = 4  # fp32 elements per 16-byte vector


@triton.jit
def _widen(x):
    # bf16 -> fp32 from the bits, the same value as x.to(tl.float32). The
    # compiler merges two .to(tl.float32) of one value, which keeps the fp32
    # row live between the forward's passes instead of the bf16 one (154
    # registers a thread instead of 82 at D = 2048).
    return (x.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(
        tl.float32, bitcast=True
    )


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    W,
    OUT,
    RSTD,
    eps,
    R,
    S: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
):
    # rows r = t * S + s of D channels; weight offset s * D. The first pass
    # loads the row and its weights, which stay in registers as bf16 for the
    # second.
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < R
    wbase = (rows % S) * D
    lane = tl.arange(0, L)
    e = tl.arange(0, 4)
    s = tl.zeros([BM, L], tl.float32)
    xs = ()
    ws = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        x = tl.load(X + rows[:, None, None] * D + col, mask=mask, other=0.0)
        xs = xs + (x,)
        ws = ws + (tl.load(W + wbase[:, None, None] + col, mask=mask, other=0.0),)
        xf = x.to(tl.float32)
        s = fma_chain(xf, xf, s, BM, L, 4)
    total = row_sum(s, BM, L)
    rstd = rsqrt_approx_ftz(tl.math.div_rn(total, tl.full([BM], D, tl.float32)) + eps)
    tl.store(RSTD + rows, rstd, mask=row_mask)
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        w1 = ws[k].to(tl.float32) + 1.0
        out = (_widen(xs[k]) * rstd[:, None, None]) * w1
        tl.store(
            OUT + rows[:, None, None] * D + col, out.to(OUT.dtype.element_ty), mask=mask
        )


@TritonLauncher
@triton.jit
def _backward_kernel(
    GRAD,
    X,
    W,
    RSTD,
    GRAD_X,
    R,
    S: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < R
    wbase = (rows % S) * D
    rstd = tl.load(RSTD + rows, mask=row_mask, other=0.0)
    r3 = rstd[:, None, None]
    lane = tl.arange(0, L)
    e = tl.arange(0, 4)
    s = tl.zeros([BM, L], tl.float32)
    xhs = ()
    gns = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        offs = rows[:, None, None] * D + col
        xh = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32) * r3
        g = tl.load(GRAD + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = (
            tl.load(W + wbase[:, None, None] + col, mask=mask, other=0.0).to(tl.float32)
            + 1.0
        )
        grad_normed = g * w1
        xhs = xhs + (xh,)
        gns = gns + (grad_normed,)
        s = fma_chain(xh, grad_normed, s, BM, L, 4)
    mean = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], D, tl.float32))[
        :, None, None
    ]
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        grad_x = tl.fma(-xhs[k], mean, gns[k]) * r3
        tl.store(
            GRAD_X + rows[:, None, None] * D + col,
            grad_x.to(GRAD_X.dtype.element_ty),
            mask=mask,
        )


@TritonLauncher
@triton.jit
def _weight_grad_partial_kernel(
    GRAD,
    X,
    RSTD,
    PART,
    row0,
    T,
    stride,
    part_strides,
    C: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # One CTA z of ATen's column sum over T rows (from row0) of the fp32
    # product grad * (x * rstd): warp y sums rows y + z * BH + (4 j + i) *
    # stride into accumulator i.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < C
    group = cols // D
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r = start + 4 * j * stride
        a0 += _product(GRAD, X, RSTD, row0 + r, r < T, cols, cmask, group, C, S)
        r = r + stride
        a1 += _product(GRAD, X, RSTD, row0 + r, r < T, cols, cmask, group, C, S)
        r = r + stride
        a2 += _product(GRAD, X, RSTD, row0 + r, r < T, cols, cmask, group, C, S)
        r = r + stride
        a3 += _product(GRAD, X, RSTD, row0 + r, r < T, cols, cmask, group, C, S)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@triton.jit
def _product(GRAD, X, RSTD, rows, row_mask, cols, cmask, group, C, S):
    # native's weight-gradient product: grad.float() * normed, normed = x * rstd
    mask = row_mask[:, None] & cmask[None, :]
    offs = rows.to(tl.int64)[:, None] * C + cols[None, :]
    g = tl.load(GRAD + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(
        RSTD + rows.to(tl.int64)[:, None] * S + group[None, :], mask=mask, other=0.0
    )
    return g * (x * rstd)


def _weight_grad(grad_TC, x_TC, rstd_R, d: int, dtype: torch.dtype) -> torch.Tensor:
    """``(grad.float() * normed).sum_to_size(C)`` in ATen's order, from the
    inputs, cast to ``dtype``: native's autograd sums that fp32 product over T
    with ATen's reduction; this runs the same reduction without forming the
    product."""
    t, c = x_TC.shape
    pieces = row_pieces(t, c, element_size=4)
    # With one row piece, the last step's store rounds the fp32 sum to dtype
    # (to nearest even, as .to(dtype) does), which saves the cast's kernel.
    out = torch.empty(
        1, c, device=x_TC.device, dtype=dtype if len(pieces) == 1 else torch.float32
    )
    cols_per_program = 128
    for k, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, c, x_TC.device)
        part = partials(1, c, height, ctas, x_TC.device)
        _weight_grad_partial_kernel[(cdiv(c, cols_per_program), ctas)](
            grad_TC,
            x_TC,
            rstd_R,
            part,
            row0,
            n,
            stride,
            part.stride(),
            C=c,
            S=c // d,
            D=d,
            BH=height,
            CB=cols_per_program,
            num_warps=4,
            enable_fp_fusion=False,
        )
        combine(part, out, ctas, accumulate=k > 0)
    return out[0].to(dtype)


def covers(x_TC: torch.Tensor, weight_C: torch.Tensor, group_size: int) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``x_TC``
    [T, C] with T >= 1 and ``weight_C`` [C], C a multiple of ``group_size``,
    and ``group_size`` a multiple of 4 below 12288."""
    return (
        x_TC.dtype == torch.bfloat16
        and weight_C.dtype == torch.bfloat16
        and x_TC.dim() == 2
        and weight_C.shape == (x_TC.shape[1],)
        and x_TC.shape[0] >= 1
        and group_size > 0
        and group_size % _VEC == 0
        and 4 * group_size < 48 * 1024
        and x_TC.shape[1] % group_size == 0
        and x_TC.is_contiguous()
        and weight_C.is_contiguous()
    )


def _launch(lanes, rows_per_program, num_warps):
    # Launch shape only; the arithmetic order doesn't depend on it.
    bm = rows_per_program or max(1, 64 // lanes)
    return bm, num_warps or max(1, bm * lanes // 32)


def forward(
    x_TC,
    weight_C,
    *,
    group_size: int,
    eps: float,
    rows_per_program=None,
    num_warps=None,
):
    """``(out_TC, rstd_R)``: the grouped offset RMSNorm and the rstd of each of
    the T * S groups, which ``backward`` takes."""
    t, c = x_TC.shape
    d = group_size
    r = t * (c // d)
    out = torch.empty_like(x_TC)
    rstd = torch.empty(r, device=x_TC.device, dtype=torch.float32)
    lanes = forward_lanes(d)
    bm, warps = _launch(lanes, rows_per_program, num_warps)
    _forward_kernel[(cdiv(r, bm),)](
        x_TC,
        weight_C,
        out,
        rstd,
        eps,
        r,
        S=c // d,
        D=d,
        L=lanes,
        K=cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return out, rstd


def backward(
    grad_TC,
    x_TC,
    weight_C,
    rstd_R,
    *,
    group_size: int,
    rows_per_program=None,
    num_warps=None,
):
    """``(grad_x_TC, grad_weight_C)`` for ``forward``'s output gradient."""
    t, c = x_TC.shape
    d = group_size
    r = t * (c // d)
    grad_x = torch.empty_like(x_TC)
    lanes = backward_lanes(d, 4)
    bm, warps = _launch(lanes, rows_per_program, num_warps)
    _backward_kernel[(cdiv(r, bm),)](
        grad_TC,
        x_TC,
        weight_C,
        rstd_R,
        grad_x,
        r,
        S=c // d,
        D=d,
        L=lanes,
        K=cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return grad_x, _weight_grad(grad_TC, x_TC, rstd_R, d, weight_C.dtype)
