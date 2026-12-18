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
  the order of ATen's reduction over dim 0 (Reduce.cuh's configuration for a
  contiguous fp32 ``[T, C]``, which depends on T and the SM count): 4 outputs
  per thread; warp y of CTA z sums rows y + 4 z + (4 j + i) * stride into
  accumulator i and adds the four in order; warps combine by a halving tree;
  the CTAs' sums are added per warp (CTAs y, y + 4, ...) and combined by the
  same tree; rows past 2^31 bytes are split into halves summed in order. It
  recomputes the product instead of storing it.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with, the
weight gradient's of ATen's reduction and the GPU's SM count; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
)

_VEC = 4  # fp32 elements per 16-byte vector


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
    # rows r = t * S + s of D channels; weight offset s * D
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < R
    wbase = (rows % S) * D
    lane = tl.arange(0, L)
    e = tl.arange(0, 4)
    s = tl.zeros([BM, L], tl.float32)
    blocks = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        x = tl.load(X + rows[:, None, None] * D + col, mask=mask, other=0.0).to(
            tl.float32
        )
        blocks = blocks + (x,)
        s = fma_chain(x, x, s, BM, L, 4)
    total = row_sum(s, BM, L)
    rstd = rsqrt_approx_ftz(tl.math.div_rn(total, tl.full([BM], D, tl.float32)) + eps)
    tl.store(RSTD + rows, rstd, mask=row_mask)
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 4 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        w1 = (
            tl.load(W + wbase[:, None, None] + col, mask=mask, other=0.0).to(tl.float32)
            + 1.0
        )
        out = (blocks[k] * rstd[:, None, None]) * w1
        tl.store(
            OUT + rows[:, None, None] * D + col, out.to(OUT.dtype.element_ty), mask=mask
        )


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


@triton.jit
def _weight_grad_partial_kernel(
    GRAD,
    X,
    RSTD,
    PART,
    row0,
    T,
    stride,
    C: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # One CTA z of ATen's column sum over T rows (from row0) of the fp32
    # product grad * (x * rstd): warp y sums rows y + z * BH + (4 j + i) *
    # stride into accumulator i, then ((a0 + a1) + a2) + a3, then a halving
    # tree over the BH warps.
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
    w = _warp_tree(((a0 + a1) + a2) + a3, BH, CB)
    tl.store(PART + z.to(tl.int64) * C + cols, w, mask=cmask)


@triton.jit
def _warp_tree(w, BH: tl.constexpr, CB: tl.constexpr):
    # [BH, CB] -> [CB]: ATen's block_y_reduce, w[y] += w[y + o] for o = BH/2 .. 1
    if BH >= 128:
        w = tl.sum(tl.reshape(w, [2, BH // 2, CB]), axis=0)
    if BH >= 64:
        w = tl.sum(tl.reshape(w, [2, min(BH, 64) // 2, CB]), axis=0)
    if BH >= 32:
        w = tl.sum(tl.reshape(w, [2, min(BH, 32) // 2, CB]), axis=0)
    if BH >= 16:
        w = tl.sum(tl.reshape(w, [2, min(BH, 16) // 2, CB]), axis=0)
    if BH >= 8:
        w = tl.sum(tl.reshape(w, [2, min(BH, 8) // 2, CB]), axis=0)
    if BH >= 4:
        w = tl.sum(tl.reshape(w, [2, min(BH, 4) // 2, CB]), axis=0)
    if BH >= 2:
        w = tl.sum(tl.reshape(w, [2, 1, CB]), axis=0)
    return tl.reshape(w, [CB])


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


@triton.jit
def _weight_grad_final_kernel(
    PART,
    OUT,
    CTAS,
    C: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # The last step of ATen's column sum: warp y adds CTAs y, y + BH, .. in
    # order, then a halving tree over the warps; a later 32-bit-indexed piece
    # of the rows adds into the output.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    y = tl.arange(0, BH)
    acc = tl.zeros([BH, CB], tl.float32)
    for k in range(0, tl.cdiv(CTAS, BH)):
        z = y + k * BH
        mask = (z < CTAS)[:, None] & cmask[None, :]
        acc += tl.load(
            PART + z.to(tl.int64)[:, None] * C + cols[None, :], mask=mask, other=0.0
        )
    out = _warp_tree(acc, BH, CB)
    if ACCUMULATE:
        out = tl.load(OUT + cols, mask=cmask, other=0.0) + out
    tl.store(OUT + cols, out, mask=cmask)


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def _column_sum_config(t: int, c: int, device: torch.device) -> tuple[int, int, int]:
    """``(warps along T, CTAs along T, row stride)`` of ATen's reduction over
    dim 0 of a contiguous fp32 ``[t, c]`` (Reduce.cuh's setReduceConfig: 512
    threads at most, 4 outputs per thread, 4 accumulators)."""
    props = torch.cuda.get_device_properties(device)
    out_vec = 4 if c % 4 == 0 else 2 if c % 2 == 0 else 1
    max_threads = 512 // out_vec
    dim0 = c // out_vec
    d0p = _last_pow2(dim0) if dim0 < max_threads else max_threads
    d1p = _last_pow2(t) if t < max_threads else max_threads
    width = min(d0p, 32)
    height = min(d1p, max_threads // width)
    width = min(d0p, max_threads // height)
    step_output = width
    if -(-t // 1) >= min(height * 16, 256):  # warps split the rows
        warps, stride = height, height
    else:
        warps, stride = 1, 1
        step_output *= height
    ctas = 1
    grid = -(-dim0 // step_output)
    target = props.multi_processor_count * (
        props.max_threads_per_multi_processor // (width * height)
    )
    per_thread = -(-t // stride)
    if warps > 1 and per_thread >= 256 and grid <= target:
        ctas = min(max(-(-target // grid), -(-per_thread // 256)), -(-per_thread // 16))
        stride *= ctas
    return warps, ctas, stride


def _row_pieces(t: int, c: int) -> list[tuple[int, int]]:
    """The row ranges ATen splits a contiguous fp32 ``[t, c]`` into so each
    one's byte offsets fit in 32 bits (halving the rows), summed in order."""
    pieces = []

    def split(start: int, n: int) -> None:
        if n * c * 4 - 3 <= 2**31 - 1:
            pieces.append((start, n))
        else:
            split(start, n // 2)
            split(start + n // 2, n - n // 2)

    split(0, t)
    return pieces


def _weight_grad(grad_TC, x_TC, rstd_R, d: int) -> torch.Tensor:
    """``(grad.float() * normed).sum_to_size(C)`` in ATen's order, from the
    inputs: native's autograd sums that fp32 product over T with ATen's
    reduction; this runs the same reduction without forming the product."""
    t, c = x_TC.shape
    out = torch.empty(c, device=x_TC.device, dtype=torch.float32)
    cols_per_program = 128
    for k, (row0, n) in enumerate(_row_pieces(t, c)):
        warps, ctas, stride = _column_sum_config(n, c, x_TC.device)
        part = torch.empty(ctas, c, device=x_TC.device, dtype=torch.float32)
        _weight_grad_partial_kernel[(triton.cdiv(c, cols_per_program), ctas)](
            grad_TC,
            x_TC,
            rstd_R,
            part,
            row0,
            n,
            stride,
            C=c,
            S=c // d,
            D=d,
            BH=warps,
            CB=cols_per_program,
            num_warps=4,
            enable_fp_fusion=False,
        )
        # With one CTA its value is final: the final step adds only +0s.
        _weight_grad_final_kernel[(triton.cdiv(c, cols_per_program),)](
            part,
            out,
            ctas,
            C=c,
            BH=warps if ctas > 1 else 1,
            CB=cols_per_program,
            ACCUMULATE=k > 0,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def check_inputs(x_TC: torch.Tensor, weight_C: torch.Tensor, group_size: int) -> None:
    """Raise ValueError for inputs these kernels don't cover."""
    if x_TC.dtype != torch.bfloat16 or weight_C.dtype != torch.bfloat16:
        raise ValueError("triton grouped_offset_rmsnorm takes bf16 x and weight")
    if x_TC.dim() != 2 or weight_C.shape != (x_TC.shape[1],):
        raise ValueError("expected x [T, C] and weight [C]")
    if x_TC.shape[1] % group_size:
        raise ValueError(
            f"C = {x_TC.shape[1]} is not a multiple of group_size = {group_size}"
        )
    if group_size % _VEC or 4 * group_size >= 48 * 1024:
        raise ValueError(
            f"group_size = {group_size}: needs a multiple of {_VEC}, below 12288"
        )
    if not (x_TC.is_contiguous() and weight_C.is_contiguous()):
        raise ValueError("expected contiguous x and weight")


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
    _forward_kernel[(triton.cdiv(r, bm),)](
        x_TC,
        weight_C,
        out,
        rstd,
        eps,
        r,
        S=c // d,
        D=d,
        L=lanes,
        K=triton.cdiv(d, _VEC * lanes),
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
    _backward_kernel[(triton.cdiv(r, bm),)](
        grad_TC,
        x_TC,
        weight_C,
        rstd_R,
        grad_x,
        r,
        S=c // d,
        D=d,
        L=lanes,
        K=triton.cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return grad_x, _weight_grad(grad_TC, x_TC, rstd_R, d).to(weight_C.dtype)
