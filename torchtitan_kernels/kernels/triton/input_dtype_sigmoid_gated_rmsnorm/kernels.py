# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``input_dtype_sigmoid_gated_rmsnorm`` that match its
native reference bit for bit on the validated environment below.

Native (eager) casts ``x`` to fp32, runs torch's native CuTe-DSL RMSNorm
(torch._native) on the fp32 rows without a weight, rounds the result to bf16,
multiplies by the bf16 weight (rounding again), multiplies by ATen's fp32
sigmoid of the gate and casts back to bf16. In backward it runs ATen's
elementwise gradients of the casts, the products and the sigmoid, the weight
gradient as ATen's sum over rows of a bf16 product, and that RMSNorm's input
gradient. These kernels do the whole forward in one pass and the backward in
one pass plus the weight gradient's final sum, with every rounding native
makes:

- RMSNorm rows of V = 128 fp32, in the fused kernel's order
  (``kernels/triton/rmsnorm_order.py``): 16-byte vectors (4 fp32), 16 lanes
  per row; lane ``c`` holds vectors ``c`` and ``c + 16`` (columns ``4 c + e``
  and ``64 + 4 c + e``), adds an fp32 fma chain over them, and the lanes
  combine by halving tree. ``rstd = rsqrt.approx.ftz(div.rn(s, V) + eps)``;
  ``y = x * rstd``.
- ``nb = bf16(y)``, ``nbw = bf16(nb * w)``; ATen's sigmoid
  ``s = 1 / (1 + exp(-g))`` with CUDA's ``expf`` and IEEE division;
  ``out = bf16(nbw * s)``.
- Backward: ``grad_gate = bf16((dy * nbw * (1 - s)) * s)`` (ATen's sigmoid
  backward of the product's gradient); ``d_nbw = bf16(dy * s)``;
  ``dn = bf16(d_nbw * w)``; the norm's input gradient over the same lanes,
  ``s = fma(x * rstd, dn, s)``, ``mean = div.rn(s, V)``,
  ``grad_x = bf16(fma(-(x * rstd), mean, dn) * rstd)`` (the norm folds that
  multiply into the subtraction when it has no weight).
- The weight gradient sums the bf16 product ``bf16(d_nbw * nb)`` over the
  M = T * H rows in the order of ATen's CUDA sum (Reduce.cuh, as
  ``kernels/triton/column_sum_order.py`` spells it out), which native's
  autograd runs on that product, without writing it. ATen's sum of a
  contiguous [M, 128] over M gives each thread 4 adjacent columns:
  - With M >= 64 its block's 4 warps split the rows (Y = 4), else one thread
    adds them all (Y = 1). With Y = 4 and ceil(M / 4) >= 256 values per
    thread, C = clamp(SMs * maxThreadsPerSM / 128, ceil(M / 1024),
    ceil(M / 64)) blocks split them too; else C = 1.
  - Warp y of block c adds rows (c + k C) Y + y, k = 0, 1, ..., the k-th into
    accumulator k % 4 (each from +0), then ((a0 + a1) + a2) + a3.
  - A block's warps fold by halving offsets, (t0 + t2) + (t1 + t3). With
    C > 1, warp y' then adds blocks y', y' + 4, ... from +0, in order, and
    those fold the same way.
  - Past 2^23 rows (32-bit indexing) the rows halve recursively, first half
    floor(M / 2); each part sums as above, and the parts add in fp32 in row
    order.
  ``grad_weight`` is the result cast to bf16.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    row_pieces,
)
from torchtitan_kernels.kernels.triton.exact_div import sigmoid_mul4
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
    split4,
    vector_width,
)

V = 128  # the head dim every model normalizes (MODEL_DIMS)
_VEC = tl.constexpr(vector_width(4))  # fp32 elements per 16-byte vector
_LANES = tl.constexpr(forward_lanes(V))
# The backward's lanes are the forward's at this width: one row layout.
assert backward_lanes(V, 4) == forward_lanes(V)


@triton.jit
def _lanes(t, BM: tl.constexpr):
    # [BM, 128] -> [BM, 16, 8]: lane c's two vectors, at columns (k * 16 + c)
    # * 4 + e, as one chain of 8 in order (k, then e)
    u = tl.permute(tl.reshape(t, [BM, 2, _LANES, _VEC]), (0, 2, 1, 3))
    return tl.reshape(u, [BM, _LANES, 2 * _VEC])


@triton.jit
def _row_dot(a, b, BM: tl.constexpr):
    # a, b: [BM, 128] fp32 -> [BM]: the row's sum of a * b in the fused
    # RMSNorm's order: each lane's fma chain over its vectors, then row_sum.
    s = tl.zeros([BM, _LANES], tl.float32)
    s = fma_chain(_lanes(a, BM), _lanes(b, BM), s, BM, _LANES, 2 * _VEC)
    return row_sum(s, BM, _LANES)


@triton.jit
def _half_cols():
    # [16, 4]: lane c's vector in one half of a row, columns 4 c + e
    return tl.arange(0, _LANES)[:, None] * _VEC + tl.arange(0, _VEC)[None, :]


@triton.jit
def _chain(a, b, s, BM: tl.constexpr):
    # s = fma(a_e, b_e, s) over a lane's 4 elements of one half, in order
    a0, a1, a2, a3 = split4(a, BM, _LANES)
    b0, b1, b2, b3 = split4(b, BM, _LANES)
    s = tl.fma(a0, b0, s)
    s = tl.fma(a1, b1, s)
    s = tl.fma(a2, b2, s)
    return tl.fma(a3, b3, s)


@triton.jit
def _row_dot2(a0, a1, b0, b1, BM: tl.constexpr):
    # The row's sum of a * b in the fused RMSNorm's order, from its halves
    # ([BM, 16, 4] each, lane c holding columns 4 c + e and 64 + 4 c + e): each
    # lane's chain over its two vectors, then the 16 lanes' halving tree, which
    # is tl.sum's butterfly over one value per lane.
    s = _chain(a0, b0, tl.zeros([BM, _LANES], tl.float32), BM)
    s = _chain(a1, b1, s, BM)
    return tl.sum(s, axis=1)


@triton.jit
def _sigmoid(g):
    # ATen's: 1 / (1 + exp(-g)), CUDA's expf, IEEE division
    return tl.math.div_rn(tl.full(g.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-g))


@triton.jit
def _forward_kernel(X, G, W, OUT, RSTD, eps, M, BM: tl.constexpr):
    N: tl.constexpr = 128
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = _half_cols()
    m3 = rmask[:, None, None]
    offs = rows[:, None, None] * N + cols[None, :, :]
    x0 = tl.load(X + offs, mask=m3, other=0.0).to(tl.float32)
    x1 = tl.load(X + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
    g0 = tl.load(G + offs, mask=m3, other=0.0).to(tl.float32)
    g1 = tl.load(G + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
    rstd = rsqrt_approx_ftz(
        tl.math.div_rn(_row_dot2(x0, x1, x0, x1, BM), tl.full([BM], N, tl.float32))
        + eps
    )
    tl.store(RSTD + rows, rstd, mask=rmask)
    r3 = rstd[:, None, None] + tl.zeros([BM, _LANES, _VEC], tl.float32)
    nw0 = -tl.load(W + cols).to(tl.float32)[None, :, :] + tl.zeros_like(x0)
    nw1 = -tl.load(W + cols + N // 2).to(tl.float32)[None, :, :] + tl.zeros_like(x1)
    # nb = bf16(x * rstd), nbw = bf16(nb * w): -nbw from -w (rounding is
    # symmetric); out = bf16(nbw * sigmoid(g)), packed (exact_div)
    nnbw0 = ((x0 * r3).to(tl.bfloat16).to(tl.float32) * nw0).to(tl.bfloat16)
    nnbw1 = ((x1 * r3).to(tl.bfloat16).to(tl.float32) * nw1).to(tl.bfloat16)
    out0 = sigmoid_mul4(nnbw0.to(tl.float32), g0)
    out1 = sigmoid_mul4(nnbw1.to(tl.float32), g1)
    tl.store(OUT + offs, out0.to(OUT.dtype.element_ty), mask=m3)
    tl.store(OUT + offs + N // 2, out1.to(OUT.dtype.element_ty), mask=m3)


@triton.jit
def _chain4(acc, YB: tl.constexpr, N: tl.constexpr):
    # acc: [4 * YB, N], row (k % 4) * YB + y -> [YB, N]: ((a0 + a1) + a2) + a3
    u = tl.permute(
        tl.reshape(acc, [2, 2, YB, N]), (2, 3, 0, 1)
    )  # [YB, N, k // 2, k % 2]
    even, odd = tl.split(u)
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    return ((a0 + a1) + a2) + a3


@triton.jit
def _backward_kernel(X, G, W, DY, RSTD, DX, DG, PART, M, C, Y: tl.constexpr):
    # One program per warp y of ATen's block c (program c * Y + y): it adds
    # rows (c + k C) Y + y, k = 0, 1, ..., the k-th into accumulator k % 4,
    # four k per tile; rows past M add +0 (acc starts at +0, so it is never -0
    # and +0 leaves it unchanged). PART[c * Y + y] = ((a0 + a1) + a2) + a3.
    N: tl.constexpr = 128
    BM: tl.constexpr = 4
    c = tl.program_id(0) // Y
    y = tl.program_id(0) % Y
    cols = tl.arange(0, N)
    w = tl.load(W + cols).to(tl.float32)[None, :]
    acc = tl.zeros([BM, N], tl.float32)
    for g0 in tl.range(c, tl.cdiv(M, Y), 4 * C, num_stages=3):
        rows = ((g0 + tl.arange(0, BM) * C) * Y + y).to(tl.int64)
        rmask = rows < M
        m2 = rmask[:, None]
        offs = rows[:, None] * N + cols[None, :]
        x = tl.load(X + offs, mask=m2, other=0.0).to(tl.float32)
        g = tl.load(G + offs, mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=m2, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)[:, None]
        xh = x * rstd
        s = _sigmoid(g)
        nb = xh.to(tl.bfloat16).to(tl.float32)
        nbw = (nb * w).to(tl.bfloat16).to(tl.float32)
        grad_gate = ((dy * nbw) * (1.0 - s)) * s
        tl.store(DG + offs, grad_gate.to(DG.dtype.element_ty), mask=m2)
        d_nbw = (dy * s).to(tl.bfloat16).to(tl.float32)
        acc += tl.where(m2, (d_nbw * nb).to(tl.bfloat16).to(tl.float32), 0.0)
        dn = (d_nbw * w).to(tl.bfloat16).to(tl.float32)
        mean = tl.math.div_rn(_row_dot(xh, dn, BM), tl.full([BM], N, tl.float32))
        dx = tl.fma(-xh, mean[:, None], dn) * rstd
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=m2)
    tl.store(PART + tl.program_id(0) * N + cols[None, :], _chain4(acc, 1, N))


@triton.jit
def _reduce_blocks_kernel(
    PART, OUT, C, Y: tl.constexpr, CB: tl.constexpr, U: tl.constexpr
):
    # Columns [CB * pid, CB * (pid + 1)). Per block, its warps fold by halving
    # offsets, (t0 + t2) + (t1 + t3). Then warp y' adds blocks y', y' + 4, ...
    # from +0 and (s0 + s2) + (s1 + s3). With C = 1 that is the one block's
    # sum (+0 adds leave it unchanged). U loads per iteration, added in order.
    j = tl.arange(0, 4)
    warps = tl.arange(0, Y)
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    s = tl.zeros([4, CB], tl.float32)
    for c0 in range(0, C, 4 * U):
        for u in tl.static_range(U):
            c = c0 + 4 * u + j
            p = tl.load(
                PART
                + ((c * Y)[:, None, None] + warps[None, :, None]) * 128
                + cols[None, None, :],
                mask=(c < C)[:, None, None],
                other=0.0,
            )  # [4, Y, CB]
            if Y == 4:
                p = tl.sum(tl.reshape(p, [4, 2, 2, CB]), axis=1)  # t[y] + t[y + 2]
                p = tl.sum(p, axis=1)
            else:
                p = tl.reshape(p, [4, CB])
            s += p
    s = tl.sum(tl.reshape(s, [2, 2, CB]), axis=0)
    tl.store(OUT + cols, tl.sum(s, axis=0).to(OUT.dtype.element_ty))


# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own.
_LAUNCH = dict(enable_fp_fusion=False)


def covers(x_THV, gate_THV, weight_V) -> bool:
    """Whether these kernels take the inputs: bf16 x and gate of one shape
    [T, H, 128] with at least one row, x contiguous, and a bf16 weight [128].
    Native's bits for other x layouts aren't checked."""
    return (
        x_THV.dtype == torch.bfloat16
        and gate_THV.dtype == torch.bfloat16
        and weight_V.dtype in (torch.bfloat16,)
        and x_THV.dim() == 3
        and x_THV.shape == gate_THV.shape
        and x_THV.shape[-1] == V
        and tuple(weight_V.shape) == (V,)
        and x_THV.numel() > 0
        and x_THV.is_contiguous()
    )


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    x_MV = x_THV.contiguous().view(-1, V)
    gate_MV = gate_THV.contiguous().view(-1, V)
    weight_V = weight_V.contiguous()
    num_rows = x_MV.shape[0]
    out_MV = torch.empty_like(x_MV)
    rstd_M = torch.empty(num_rows, device=x_MV.device, dtype=torch.float32)
    # Rows don't interact: any block of rows (tuned at 64k tokens).
    block_rows = 16
    _forward_kernel[(triton.cdiv(num_rows, block_rows),)](
        x_MV,
        gate_MV,
        weight_V,
        out_MV,
        rstd_M,
        eps,
        num_rows,
        BM=block_rows,
        num_warps=4,
        **_LAUNCH,
    )
    return out_MV.view(x_THV.shape), rstd_M


def backward(grad_THV, x_THV, gate_THV, weight_V, rstd_M):
    """``x``'s, the gate's and the weight's gradients."""
    x_MV = x_THV.contiguous().view(-1, V)
    gate_MV = gate_THV.contiguous().view(-1, V)
    grad_MV = grad_THV.contiguous().view(-1, V)
    weight_V = weight_V.contiguous()
    num_rows = x_MV.shape[0]
    grad_x_MV = torch.empty_like(x_MV)
    grad_gate_MV = torch.empty_like(x_MV)
    # ATen's sum of the bf16 product over rows (column_sum_order): its row
    # pieces, and per piece its warps and CTAs along the rows.
    segments = row_pieces(num_rows, V, element_size=2)
    grad_weight_V = None
    for row0, rows in segments:
        warps, blocks, _ = column_sum_config(rows, V, x_MV.device)
        part = torch.empty(blocks * warps, V, device=x_MV.device, dtype=torch.float32)
        end = row0 + rows
        _backward_kernel[(blocks * warps,)](
            x_MV[row0:end],
            gate_MV[row0:end],
            weight_V,
            grad_MV[row0:end],
            rstd_M[row0:end],
            grad_x_MV[row0:end],
            grad_gate_MV[row0:end],
            part,
            rows,
            blocks,
            Y=warps,
            num_warps=2,
            **_LAUNCH,
        )
        # One segment: cast to the weight's dtype in the kernel. Several: ATen
        # adds their fp32 sums in row order.
        out_dtype = weight_V.dtype if len(segments) == 1 else torch.float32
        segment_V = torch.empty(V, device=x_MV.device, dtype=out_dtype)
        block_columns = 2  # tuned: the blocks' sums are serial per column
        _reduce_blocks_kernel[(V // block_columns,)](
            part,
            segment_V,
            blocks,
            Y=warps,
            CB=block_columns,
            U=64,
            num_warps=1,
            **_LAUNCH,
        )
        grad_weight_V = (
            segment_V if grad_weight_V is None else grad_weight_V + segment_V
        )
    return (
        grad_x_MV.view(x_THV.shape),
        grad_gate_MV.view(x_THV.shape),
        grad_weight_V.to(weight_V.dtype),
    )
