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

These kernels run the forward as one pointwise pass. The backward sums both
products in the order of ATen's reduction, in one of two ways:
- one pass (many tokens): one program per CTA of that reduction computes its
  rows' ``grad_a`` and ``grad_b`` and sums their products as the CTA would;
- two passes (few tokens, where the reduction has few CTAs): a pointwise pass
  writes ``grad_a``, ``grad_b`` and the two fp32 products, then a kernel sums
  them per CTA.

A last kernel combines the CTAs' sums and applies the per-head tail. The
column sum follows Reduce.cuh's configuration for a contiguous fp32 ``[T, H]``,
which depends on T and the SM count (as in
``kernels/triton/grouped_offset_rmsnorm``):
- 4, 2 or 1 outputs per thread, as H % 4 and H % 2 allow;
- warp y of CTA z sums rows y + BH z + (4 j + i) stride into accumulator i
  and adds the four in order;
- warps combine by a halving tree;
- the CTAs' sums are added per warp (CTAs y, y + BH, ...) and combined by the
  same tree;
- rows past 2^31 bytes are split into halves summed in order.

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
    INT64: tl.constexpr,
):
    offs, mask, h = _flat(N, H, BLOCK, INT64)
    neg_exp = -libdevice.exp(tl.load(A_LOG + h, mask=mask, other=0.0).to(tl.float32))
    x = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    x = x + tl.load(DT + h, mask=mask, other=0.0).to(tl.float32)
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
def _warp_tree(w, BH: tl.constexpr, CB: tl.constexpr):
    # [BH, CB] -> [CB]: ATen's block_y_reduce, w[y] += w[y + o] for o = BH/2 .. 1
    # (BH <= 512: 4, 2 or 1 outputs per thread, 512 threads at most).
    if BH >= 512:
        w = tl.sum(tl.reshape(w, [2, 256, CB]), axis=0)
    if BH >= 256:
        w = tl.sum(tl.reshape(w, [2, 128, CB]), axis=0)
    if BH >= 128:
        w = tl.sum(tl.reshape(w, [2, 64, CB]), axis=0)
    if BH >= 64:
        w = tl.sum(tl.reshape(w, [2, 32, CB]), axis=0)
    if BH >= 32:
        w = tl.sum(tl.reshape(w, [2, 16, CB]), axis=0)
    if BH >= 16:
        w = tl.sum(tl.reshape(w, [2, 8, CB]), axis=0)
    if BH >= 8:
        w = tl.sum(tl.reshape(w, [2, 4, CB]), axis=0)
    if BH >= 4:
        w = tl.sum(tl.reshape(w, [2, 2, CB]), axis=0)
    if BH >= 2:
        w = tl.sum(tl.reshape(w, [2, 1, CB]), axis=0)
    return tl.reshape(w, [CB])


@triton.jit
def _store_partials(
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
    H,
    ctas_per_warp,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z's sums: ((a0 + a1) + a2) + a3 per warp, then a halving tree over
    # the BH warps. PART is [2, H, BH, ctas_per_warp]: CTA z's sums go to
    # warp z % BH's slot z // BH, so each chain of the final kernel is
    # contiguous.
    part = cols * (BH * ctas_per_warp) + (z % BH) * ctas_per_warp + z // BH
    tl.store(PART + part, _warp_tree(((a0 + a1) + a2) + a3, BH, CB), mask=cmask)
    tl.store(
        PART + H * BH * ctas_per_warp + part,
        _warp_tree(((b0 + b1) + b2) + b3, BH, CB),
        mask=cmask,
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
    ctas_per_warp,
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
    _store_partials(
        PART, a0, a1, a2, a3, b0, b1, b2, b3, z, cols, cmask, H, ctas_per_warp, BH, CB
    )


@triton.jit
def _column_partial_kernel(
    P0,
    P1,
    PART,
    T,
    stride,
    H,
    ctas_per_warp,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # CTA z of ATen's column sums of two fp32 [T, H] (T < 2^31 bytes / H):
    # warp y adds rows y + z * BH + (4 j + i) * stride into accumulator i, j
    # in order.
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
    _store_partials(
        PART, a0, a1, a2, a3, b0, b1, b2, b3, z, cols, cmask, H, ctas_per_warp, BH, CB
    )


@triton.jit
def _column_final_kernel(
    PART,
    SUMS,
    A_LOG,
    GRAD_A_LOG,
    GRAD_DT,
    ctas,
    ctas_per_warp,
    H,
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
    # After the last piece, native's per-head tail: A_log's gradient is
    # -sum * exp(A_log) (neg's and exp's backward), each cast to its
    # parameter's dtype.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    w = tl.program_id(1)
    cmask = cols < H
    PART += w * (H * BH * ctas_per_warp)
    if ctas == 1:
        s = tl.load(PART + cols * (BH * ctas_per_warp), mask=cmask, other=0.0)
    else:
        # One chain per (warp, column), 4 CTAs per load, in order.
        y = tl.arange(0, BH)
        chain = (cols[None, :] * BH + y[:, None]) * ctas_per_warp
        chain = tl.reshape(chain, [BH * CB])
        first = tl.reshape(tl.broadcast_to(y[:, None], [BH, CB]), [BH * CB])
        valid = tl.reshape(tl.broadcast_to(cmask[None, :], [BH, CB]), [BH * CB])
        acc = tl.zeros([BH * CB], tl.float32)
        m4 = tl.arange(0, 4)
        for kk in range(0, tl.cdiv(ctas_per_warp, 4 * UNROLL)):
            for u in tl.static_range(UNROLL):
                m = (kk * UNROLL + u) * 4 + m4
                mask = valid[:, None] & (first[:, None] + m[None, :] * BH < ctas)
                x = tl.load(PART + chain[:, None] + m[None, :], mask=mask, other=0.0)
                even, odd = tl.split(tl.reshape(x, [BH * CB, 2, 2]))
                x0, x2 = tl.split(even)
                x1, x3 = tl.split(odd)
                acc = (((acc + x0) + x1) + x2) + x3
        s = _warp_tree(tl.reshape(acc, [BH, CB]), BH, CB)
    if ACCUMULATE:
        s = tl.load(SUMS + w * H + cols, mask=cmask, other=0.0) + s
    if TAIL:
        if w == 0:
            e = libdevice.exp(
                tl.load(A_LOG + cols, mask=cmask, other=0.0).to(tl.float32)
            )
            tl.store(
                GRAD_A_LOG + cols, (-s * e).to(GRAD_A_LOG.dtype.element_ty), mask=cmask
            )
        else:
            tl.store(GRAD_DT + cols, s.to(GRAD_DT.dtype.element_ty), mask=cmask)
    else:
        tl.store(SUMS + w * H + cols, s, mask=cmask)


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def _column_sum_config(t: int, c: int, device: torch.device) -> tuple[int, int, int]:
    """``(warps along T, CTAs along T, row stride)`` of ATen's reduction over
    dim 0 of a contiguous fp32 ``[t, c]`` (Reduce.cuh's setReduceConfig: 512
    threads at most, 4, 2 or 1 outputs per thread, 4 accumulators)."""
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
    if t >= min(height * 16, 256):  # warps split the rows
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


# Elements per program of the pointwise kernels.
_BLOCK = 1024


def forward(a_TH, b_TH, A_log_H, dt_bias_H):
    """``(g_TH, beta_TH)``: fp32 and ``b_TH``'s dtype."""
    t, h = a_TH.shape
    g = torch.empty(t, h, device=a_TH.device, dtype=torch.float32)
    beta = torch.empty_like(b_TH)
    n = t * h
    _forward_kernel[(triton.cdiv(n, _BLOCK),)](
        a_TH,
        b_TH,
        A_log_H,
        dt_bias_H,
        g,
        beta,
        n,
        H=h,
        BLOCK=_BLOCK,
        INT64=n + _BLOCK > 2**31 - 1,
        num_warps=_BLOCK // 256,
        **_OPTIONS,
    )
    return g, beta


def backward(grad_g_TH, grad_beta_TH, a_TH, beta_TH, A_log_H, dt_bias_H):
    """``(grad_a, grad_b, grad_A_log, grad_dt_bias)``."""
    t, h = a_TH.shape
    device = a_TH.device
    grad_a = torch.empty_like(a_TH)
    grad_b = torch.empty_like(beta_TH)
    pieces = _row_pieces(t, h)
    configs = [_column_sum_config(rows, h, device) for _, rows in pieces]
    # Column blocks of the one-pass kernel: H's largest power-of-2 factor, so
    # no lane is masked for the models' H (12, 48, and powers of 2).
    fused_cb = min(h & -h, 128)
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
    grad_dt = torch.empty_like(dt_bias_H)
    sums = torch.empty(2, h, device=device, dtype=torch.float32)
    cb = min(triton.next_power_of_2(h), 128)
    for k, ((row0, rows), (warps, ctas, stride)) in enumerate(zip(pieces, configs)):
        # Each warp's CTAs, padded to 16 so the final kernel's loads align.
        ctas_per_warp = triton.cdiv(triton.cdiv(ctas, warps), 16) * 16
        part = torch.empty(
            2, h, warps, ctas_per_warp, device=device, dtype=torch.float32
        )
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
                ctas_per_warp,
                BH=warps,
                CB=fused_cb,
                num_warps=max(1, min(4, warps * fused_cb // 64)),
                **_OPTIONS,
            )
        else:
            num_warps = max(1, min(16, warps * cb // 32))
            per_thread = max(1, warps * cb // (32 * num_warps))
            _column_partial_kernel[(triton.cdiv(h, cb), ctas)](
                prod_sp[piece],
                prod_dt[piece],
                part,
                rows,
                stride,
                h,
                ctas_per_warp,
                BH=warps,
                CB=cb,
                UNROLL=max(1, _PARTIAL_LOADS // (8 * per_thread)),
                num_warps=num_warps,
                **_OPTIONS,
            )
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
            ctas_per_warp,
            h,
            BH=warps,
            CB=final_cb,
            UNROLL=_FINAL_UNROLL,
            ACCUMULATE=k > 0,
            TAIL=k == len(pieces) - 1,
            num_warps=max(1, min(16, warps * final_cb // 32)),
            **_OPTIONS,
        )
    return grad_a, grad_b, grad_A_log, grad_dt
