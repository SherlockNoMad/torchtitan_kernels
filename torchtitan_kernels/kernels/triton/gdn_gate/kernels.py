# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``gdn_gate`` that match its native reference bit for bit
on the validated environment below.

Native computes ``g = -exp(A_log.float()) * softplus(a.float() + dt_bias)`` and
``beta = sigmoid(b)`` with ATen's elementwise kernels: fp32 opmath, CUDA's
accurate ``exp`` and ``log1p`` (libdevice here), IEEE division, softplus's
threshold 20. Its backward forms, per element:
- ``grad_b = bf16((grad_beta * (1 - beta)) * beta)``;
- ``grad_sp = grad_g * neg_exp``, then softplus's backward ``x > 20 ? grad_sp :
  (grad_sp * z) / (z + 1)`` with ``z = exp(x)``, whose bf16 cast is
  ``grad_a``.

It also sums two fp32 products over T for the parameters:
- ``dt_bias``'s gradient sums that softplus backward;
- ``A_log``'s sums ``grad_g * softplus(x)``, then negates it and multiplies by
  ``exp(A_log)``.

Both sums use ATen's reduction over dim 0 of a contiguous fp32 ``[T, H]``
(``sum_to_size``).

These kernels run the forward as one pointwise pass: with many elements, a
tile kernel whose threads compute exp(A_log) once per column they hold, and
otherwise a flat kernel. The backward sums both products in the order of
ATen's reduction, in one of two ways:
- one pass (many tokens): one program per CTA of that reduction computes its
  rows' ``grad_a`` and ``grad_b`` and sums their products as the CTA would;
- two passes (few tokens, where the reduction has few CTAs): a pointwise pass
  writes ``grad_a``, ``grad_b`` and the two fp32 products, then a kernel sums
  them per CTA.

A last kernel combines the CTAs' sums and applies the per-head tail; with a
single CTA, the two-pass sum kernel applies it. The column sum follows
Reduce.cuh's configuration for a contiguous fp32 ``[T, H]``, which depends on
T and the SM count (``kernels/triton/column_sum_order.py``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The elementwise math is CUDA's libdevice, compiled
without flushing denormals (``enable_reflect_ftz=False``). The column
sums' order is ATen's reduction on the GPU's SM count; other torch builds or
GPUs can change it.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine_partials,
    partials,
    row_pieces,
    store_partials,
    warp_tree,
)

# softplus's default threshold: above it, softplus(x) = x and its gradient is 1.
_THRESHOLD = tl.constexpr(20.0)
# No fma contraction, and libdevice without flushing denormals: exp(a + dt)
# below about -87 is a denormal that native keeps.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# The column sums are chains of dependent adds, so each thread loads ahead to
# hide the memory latency: up to 64 values per thread in the two-pass sums (4
# accumulators, 2 sums, unrolled rows), 16 loads of 4 CTAs in the final one.
_PARTIAL_LOADS = 64
_FINAL_UNROLL = 16
# The one-pass backward runs one program per CTA of ATen's column sums and
# column block. With fewer programs than this (about one per SM of the
# validated GPU; few tokens), the two-pass backward, whose pointwise pass
# runs over every element at once, is faster.
_MIN_FUSED_PROGRAMS = 128
# Its column blocks: at most this many columns. Narrower blocks give each
# program fewer registers and the grid more programs; at H = 128, 16 columns
# take 0.82x the time of 128 at 256k tokens (GB300).
_FUSED_COLUMNS = 16


@triton.jit
def _flat(N, H: tl.constexpr, BLOCK: tl.constexpr, INT64: tl.constexpr):
    # A block of the flat [T, H] inputs: element offsets, mask, columns.
    if INT64:
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    else:
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    return offs, offs < N, offs % H


@triton.jit
def _forward_kernel(
    A,
    B,
    A_LOG,
    DT,
    G,
    BETA,
    N,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Fewer than _TILE_MIN elements: 32-bit offsets.
    offs, mask, h = _flat(N, H, BLOCK, False)
    neg_exp = -libdevice.exp(tl.load(A_LOG + h, mask=mask, other=0.0).to(tl.float32))
    dt = tl.load(DT + h, mask=mask, other=0.0).to(tl.float32)
    _gates(A, B, G, BETA, offs, mask, neg_exp, dt)


@triton.jit
def _forward_tile_kernel(
    A,
    B,
    A_LOG,
    DT,
    G,
    BETA,
    T,
    H: tl.constexpr,
    CB: tl.constexpr,
    ROWS: tl.constexpr,
    INT64: tl.constexpr,
):
    # ROWS rows, in column groups of CB (a power-of-2 factor of H): each
    # thread computes exp(A_log) and loads dt once per column it holds, for
    # all of its rows.
    if INT64:
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    else:
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    mask = rows[:, None] < T
    for grp in range(H // CB):
        cols = grp * CB + tl.arange(0, CB)
        neg_exp = -libdevice.exp(tl.load(A_LOG + cols).to(tl.float32))
        dt = tl.load(DT + cols).to(tl.float32)
        # 4 adjacent values per thread, one 16-byte store of g: the loads
        # take the stores' layout, with no exchange through shared memory.
        offs = tl.max_contiguous(rows[:, None] * H + cols[None, :], [1, 4])
        _gates(A, B, G, BETA, offs, mask, neg_exp[None, :], dt[None, :])


@triton.jit
def _gates(A, B, G, BETA, offs, mask, neg_exp, dt):
    # g = neg_exp * softplus(a + dt) and beta = sigmoid(b) at offs.
    x = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32) + dt
    # ATen's softplus with beta 1: x > 20 ? x : log1p(exp(x))
    sp = tl.where(x > _THRESHOLD, x, libdevice.log1p(libdevice.exp(x)))
    tl.store(G + offs, neg_exp * sp, mask=mask)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    beta = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-b))
    tl.store(BETA + offs, beta.to(BETA.dtype.element_ty), mask=mask)


@triton.jit
def _load(GRAD_G, GRAD_BETA, A, BETA, offs, mask):
    # One block's backward inputs, in fp32.
    return (
        tl.load(GRAD_G + offs, mask=mask, other=0.0),
        tl.load(GRAD_BETA + offs, mask=mask, other=0.0).to(tl.float32),
        tl.load(A + offs, mask=mask, other=0.0).to(tl.float32),
        tl.load(BETA + offs, mask=mask, other=0.0).to(tl.float32),
    )


@triton.jit
def _grads(GRAD_A, GRAD_B, offs, mask, grad_g, grad_beta, a, beta, dt, neg_exp):
    # One block of the backward: writes grad_a and grad_b, and returns the
    # two fp32 products native sums over T: grad_g * softplus(x) (A_log's)
    # and softplus's backward (dt_bias's).
    tl.store(
        GRAD_B + offs,
        ((grad_beta * (1.0 - beta)) * beta).to(GRAD_B.dtype.element_ty),
        mask=mask,
    )
    x = a + dt
    grad_sp = grad_g * neg_exp
    ez = libdevice.exp(x)
    grad_x = tl.where(x > _THRESHOLD, grad_sp, tl.math.div_rn(grad_sp * ez, ez + 1.0))
    tl.store(GRAD_A + offs, grad_x.to(GRAD_A.dtype.element_ty), mask=mask)
    sp = tl.where(x > _THRESHOLD, x, libdevice.log1p(ez))
    return grad_g * sp, grad_x


@triton.jit
def _backward_kernel(
    GRAD_G,
    GRAD_BETA,
    A,
    BETA,
    A_LOG,
    DT,
    GRAD_A,
    GRAD_B,
    PROD_SP,
    PROD_DT,
    N,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    INT64: tl.constexpr,
):
    # The pointwise pass of the two-pass backward: grad_a, grad_b and both
    # products.
    offs, mask, h = _flat(N, H, BLOCK, INT64)
    dt = tl.load(DT + h, mask=mask, other=0.0).to(tl.float32)
    neg_exp = -libdevice.exp(tl.load(A_LOG + h, mask=mask, other=0.0).to(tl.float32))
    grad_g, grad_beta, a, beta = _load(GRAD_G, GRAD_BETA, A, BETA, offs, mask)
    prod_sp, prod_dt = _grads(
        GRAD_A, GRAD_B, offs, mask, grad_g, grad_beta, a, beta, dt, neg_exp
    )
    tl.store(PROD_SP + offs, prod_sp, mask=mask)
    tl.store(PROD_DT + offs, prod_dt, mask=mask)


@triton.jit
def _store_both(
    PART,
    a0,
    a1,
    a2,
    a3,
    b0,
    b1,
    b2,
    b3,
    z,
    cols,
    cmask,
    part_strides,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z's results of both sums, in PART [2, H, BH, slots].
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)
    store_partials(
        PART + part_strides[0], b0, b1, b2, b3, z, cols, cmask, part_strides, BH, CB
    )


@triton.jit
def _fused_backward_kernel(
    GRAD_G,
    GRAD_BETA,
    A,
    BETA,
    A_LOG,
    DT,
    GRAD_A,
    GRAD_B,
    PART,
    T,
    stride,
    H,
    part_strides,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # The one-pass backward: CTA z of ATen's column sums (as
    # _column_partial_kernel) over the products of its own rows, which it
    # computes as _backward_kernel does, writing their grad_a and grad_b. Each
    # step loads its four row tiles before it writes any of them: a load
    # can't move above a store the compiler can't prove disjoint, and would
    # wait out each tile's memory latency in turn.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < H
    dt = tl.load(DT + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    neg_exp = -libdevice.exp(
        tl.load(A_LOG + cols, mask=cmask, other=0.0).to(tl.float32)
    )[None, :]
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    b0 = tl.zeros([BH, CB], tl.float32)
    b1 = tl.zeros([BH, CB], tl.float32)
    b2 = tl.zeros([BH, CB], tl.float32)
    b3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r = start + 4 * j * stride
        o0 = r[:, None] * H + cols[None, :]
        o1 = o0 + stride * H
        o2 = o1 + stride * H
        o3 = o2 + stride * H
        m0 = (r < T)[:, None] & cmask[None, :]
        m1 = (r + stride < T)[:, None] & cmask[None, :]
        m2 = (r + 2 * stride < T)[:, None] & cmask[None, :]
        m3 = (r + 3 * stride < T)[:, None] & cmask[None, :]
        g0, gb0, x0, be0 = _load(GRAD_G, GRAD_BETA, A, BETA, o0, m0)
        g1, gb1, x1, be1 = _load(GRAD_G, GRAD_BETA, A, BETA, o1, m1)
        g2, gb2, x2, be2 = _load(GRAD_G, GRAD_BETA, A, BETA, o2, m2)
        g3, gb3, x3, be3 = _load(GRAD_G, GRAD_BETA, A, BETA, o3, m3)
        p, q = _grads(GRAD_A, GRAD_B, o0, m0, g0, gb0, x0, be0, dt, neg_exp)
        a0 += tl.where(m0, p, 0.0)
        b0 += tl.where(m0, q, 0.0)
        p, q = _grads(GRAD_A, GRAD_B, o1, m1, g1, gb1, x1, be1, dt, neg_exp)
        a1 += tl.where(m1, p, 0.0)
        b1 += tl.where(m1, q, 0.0)
        p, q = _grads(GRAD_A, GRAD_B, o2, m2, g2, gb2, x2, be2, dt, neg_exp)
        a2 += tl.where(m2, p, 0.0)
        b2 += tl.where(m2, q, 0.0)
        p, q = _grads(GRAD_A, GRAD_B, o3, m3, g3, gb3, x3, be3, dt, neg_exp)
        a3 += tl.where(m3, p, 0.0)
        b3 += tl.where(m3, q, 0.0)
    _store_both(
        PART, a0, a1, a2, a3, b0, b1, b2, b3, z, cols, cmask, part_strides, BH, CB
    )


@triton.jit
def _column_partial_kernel(
    P0,
    P1,
    PART,
    T,
    stride,
    H,
    part_strides,
    A_LOG,
    GRAD_A_LOG,
    GRAD_DT,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    TAIL: tl.constexpr,
):
    # CTA z of ATen's column sums of two fp32 [T, H] (T < 2^31 bytes / H):
    # warp y adds rows y + z * BH + (4 j + i) * stride into accumulator i, j
    # in order. With TAIL (one CTA, one piece of rows) its sums are final,
    # and it writes the parameters' gradients itself.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < H
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    b0 = tl.zeros([BH, CB], tl.float32)
    b1 = tl.zeros([BH, CB], tl.float32)
    b2 = tl.zeros([BH, CB], tl.float32)
    b3 = tl.zeros([BH, CB], tl.float32)
    for jj in range(0, tl.cdiv(tl.cdiv(T, 4 * stride), UNROLL)):
        for u in tl.static_range(UNROLL):
            r = start + 4 * (jj * UNROLL + u) * stride
            offs = r[:, None] * H + cols[None, :]
            mask = (r < T)[:, None] & cmask[None, :]
            a0 += tl.load(P0 + offs, mask=mask, other=0.0)
            b0 += tl.load(P1 + offs, mask=mask, other=0.0)
            mask = (r + stride < T)[:, None] & cmask[None, :]
            a1 += tl.load(P0 + offs + stride * H, mask=mask, other=0.0)
            b1 += tl.load(P1 + offs + stride * H, mask=mask, other=0.0)
            mask = (r + 2 * stride < T)[:, None] & cmask[None, :]
            a2 += tl.load(P0 + offs + 2 * stride * H, mask=mask, other=0.0)
            b2 += tl.load(P1 + offs + 2 * stride * H, mask=mask, other=0.0)
            mask = (r + 3 * stride < T)[:, None] & cmask[None, :]
            a3 += tl.load(P0 + offs + 3 * stride * H, mask=mask, other=0.0)
            b3 += tl.load(P1 + offs + 3 * stride * H, mask=mask, other=0.0)
    if TAIL:
        s = warp_tree(((a0 + a1) + a2) + a3, BH, CB)
        _param_grad(A_LOG, GRAD_A_LOG, GRAD_DT, cols, cmask, s, 0)
        s = warp_tree(((b0 + b1) + b2) + b3, BH, CB)
        _param_grad(A_LOG, GRAD_A_LOG, GRAD_DT, cols, cmask, s, 1)
    else:
        _store_both(
            PART, a0, a1, a2, a3, b0, b1, b2, b3, z, cols, cmask, part_strides, BH, CB
        )


@triton.jit
def _param_grad(A_LOG, GRAD_A_LOG, GRAD_DT, cols, cmask, s, w):
    # Native's per-head tail of sum w (0: A_log's, 1: dt_bias's): A_log's
    # gradient is -sum * exp(A_log) (neg's and exp's backward), cast to its
    # dtype as A_log.float()'s backward does; dt_bias's is the fp32 sum
    # itself, as the fp32 add's backward hands it on (GRAD_DT is fp32).
    if w == 0:
        e = libdevice.exp(tl.load(A_LOG + cols, mask=cmask, other=0.0).to(tl.float32))
        tl.store(
            GRAD_A_LOG + cols, (-s * e).to(GRAD_A_LOG.dtype.element_ty), mask=cmask
        )
    else:
        tl.store(GRAD_DT + cols, s.to(GRAD_DT.dtype.element_ty), mask=cmask)


@triton.jit
def _column_final_kernel(
    PART,
    SUMS,
    A_LOG,
    GRAD_A_LOG,
    GRAD_DT,
    ctas,
    H,
    part_strides,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    TAIL: tl.constexpr,
):
    # The last step of ATen's column sums, for sum w (0: A_log's, 1:
    # dt_bias's): warp y adds CTAs y, y + BH, .. in order, then a halving
    # tree over the warps (one CTA's sums are final). A later
    # 32-bit-indexed piece of the rows adds into the running fp32 sums.
    # After the last piece, native's per-head tail (_param_grad).
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    w = tl.program_id(1)
    cmask = cols < H
    PART += w * part_strides[0]
    s = combine_partials(PART, ctas, cols, cmask, part_strides, BH, CB, UNROLL)
    if ACCUMULATE:
        s = tl.load(SUMS + w * H + cols, mask=cmask, other=0.0) + s
    if TAIL:
        _param_grad(A_LOG, GRAD_A_LOG, GRAD_DT, cols, cmask, s, w)
    else:
        tl.store(SUMS + w * H + cols, s, mask=cmask)


def covers(a_TH, b_TH, A_log_H, dt_bias_H) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``a_TH`` and
    ``b_TH`` [T, H] with T >= 1 and H >= 2, and fp32 or bf16 ``A_log_H`` and
    ``dt_bias_H`` [H]. With one head ATen sums the parameters' gradients as a
    contiguous vector, in another order."""
    if a_TH.dtype != torch.bfloat16 or b_TH.dtype != torch.bfloat16:
        return False
    params = (A_log_H, dt_bias_H)
    if not all(p.dtype in (torch.float32, torch.bfloat16) for p in params):
        return False
    if not all(x.is_contiguous() for x in (a_TH, b_TH, *params)):
        return False
    if a_TH.dim() != 2 or b_TH.shape != a_TH.shape:
        return False
    t, h = a_TH.shape
    return t >= 1 and h >= 2 and all(p.shape == (h,) for p in params)


# Elements per program of the backward's pointwise kernel.
_BLOCK = 1024
# The forward's launch shapes, tuned on GB300. From _TILE_MIN elements on
# (the models' H from 64k tokens on), the forward is bound by its math: the
# tile kernel computes exp(A_log) per column rather than per element, with
# _TILE_ELEMENTS per program when a column group is all of H, and
# _GROUP_ELEMENTS per group otherwise. With fewer elements, the flat
# kernel's small programs finish sooner.
_TILE_MIN = 2**22
_TILE_ELEMENTS = 1024
_GROUP_ELEMENTS = 512
_FLAT_BLOCK = 256
_FORWARD_WARPS = 2


def forward(a_TH, b_TH, A_log_H, dt_bias_H):
    """``(g_TH, beta_TH)``: fp32 and ``b_TH``'s dtype."""
    t, h = a_TH.shape
    g = torch.empty(t, h, device=a_TH.device, dtype=torch.float32)
    beta = torch.empty_like(b_TH)
    n = t * h
    args = (a_TH, b_TH, A_log_H, dt_bias_H, g, beta)
    opts = dict(num_warps=_FORWARD_WARPS, **_OPTIONS)
    if n >= _TILE_MIN:
        cb = min(h & -h, 128)
        rows = (_TILE_ELEMENTS if cb == h else _GROUP_ELEMENTS) // cb
        _forward_tile_kernel[(triton.cdiv(t, rows),)](
            *args,
            t,
            H=h,
            CB=cb,
            ROWS=rows,
            INT64=(t + rows) * h > 2**31 - 1,
            **opts,
        )
    else:
        _forward_kernel[(triton.cdiv(n, _FLAT_BLOCK),)](
            *args, n, H=h, BLOCK=_FLAT_BLOCK, **opts
        )
    return g, beta


def backward(grad_g_TH, grad_beta_TH, a_TH, beta_TH, A_log_H, dt_bias_H):
    """``(grad_a, grad_b, grad_A_log, grad_dt_bias)``."""
    t, h = a_TH.shape
    device = a_TH.device
    grad_a = torch.empty_like(a_TH)
    grad_b = torch.empty_like(beta_TH)
    pieces = row_pieces(t, h, element_size=4)
    configs = [column_sum_config(rows, h, device) for _, rows in pieces]
    # Column blocks of the one-pass kernel: H's largest power-of-2 factor up
    # to _FUSED_COLUMNS, so no lane is masked for the models' H (12, 48, and
    # powers of 2).
    fused_cb = min(h & -h, _FUSED_COLUMNS)
    # Pieces only exist when the rows are many, so the first decides.
    fused = configs[0][1] * (h // fused_cb) >= _MIN_FUSED_PROGRAMS
    if not fused:
        prod_sp = torch.empty(t, h, device=device, dtype=torch.float32)
        prod_dt = torch.empty(t, h, device=device, dtype=torch.float32)
        n = t * h
        _backward_kernel[(triton.cdiv(n, _BLOCK),)](
            grad_g_TH,
            grad_beta_TH,
            a_TH,
            beta_TH,
            A_log_H,
            dt_bias_H,
            grad_a,
            grad_b,
            prod_sp,
            prod_dt,
            n,
            H=h,
            BLOCK=_BLOCK,
            INT64=n + _BLOCK > 2**31 - 1,
            num_warps=4,
            **_OPTIONS,
        )
    grad_A_log = torch.empty_like(A_log_H)
    # fp32 whatever dt_bias's dtype: native reads dt_bias in an fp32 add
    # (a.float() + dt_bias), whose backward hands on the fp32 sum. Autograd
    # casts it to the parameter's grad dtype: dt_bias's own for a plain bf16
    # leaf, but fp32 for FSDP's unsharded parameter (grad_dtype = the reduce
    # dtype), whose gradient must then be the unrounded sum.
    grad_dt = torch.empty(h, device=device, dtype=torch.float32)
    sums = torch.empty(2, h, device=device, dtype=torch.float32)
    cb = min(triton.next_power_of_2(h), 128)
    for k, ((row0, rows), (warps, ctas, stride)) in enumerate(zip(pieces, configs)):
        part = partials(2, h, warps, ctas, device)
        piece = slice(row0, row0 + rows)
        if fused:
            _fused_backward_kernel[(h // fused_cb, ctas)](
                grad_g_TH[piece],
                grad_beta_TH[piece],
                a_TH[piece],
                beta_TH[piece],
                A_log_H,
                dt_bias_H,
                grad_a[piece],
                grad_b[piece],
                part,
                rows,
                stride,
                h,
                part.stride(),
                BH=warps,
                CB=fused_cb,
                num_warps=max(1, min(4, warps * fused_cb // 64)),
                **_OPTIONS,
            )
        else:
            num_warps = max(1, min(16, warps * cb // 32))
            per_thread = max(1, warps * cb // (32 * num_warps))
            # One CTA and one piece: the partial sums are final.
            tail = ctas == 1 and len(pieces) == 1
            _column_partial_kernel[(triton.cdiv(h, cb), ctas)](
                prod_sp[piece],
                prod_dt[piece],
                part,
                rows,
                stride,
                h,
                part.stride(),
                A_log_H,
                grad_A_log,
                grad_dt,
                BH=warps,
                CB=cb,
                UNROLL=max(1, _PARTIAL_LOADS // (8 * per_thread)),
                TAIL=tail,
                num_warps=num_warps,
                **_OPTIONS,
            )
            if tail:
                break
        # Narrow column blocks, one chain per thread: each chain of adds over
        # the CTAs is long, so it keeps many loads in flight.
        final_cb = min(cb, max(1, 32 // warps))
        _column_final_kernel[(triton.cdiv(h, final_cb), 2)](
            part,
            sums,
            A_log_H,
            grad_A_log,
            grad_dt,
            ctas,
            h,
            part.stride(),
            BH=warps,
            CB=final_cb,
            UNROLL=_FINAL_UNROLL,
            ACCUMULATE=k > 0,
            TAIL=k == len(pieces) - 1,
            num_warps=max(1, min(16, warps * final_cb // 32)),
            **_OPTIONS,
        )
    return grad_a, grad_b, grad_A_log, grad_dt
