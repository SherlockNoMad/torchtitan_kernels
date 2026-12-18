# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``silu_gated_rmsnorm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) casts ``x``, the weight and the gate to fp32, runs torch's
native CuTe-DSL RMSNorm (torch._native) on the fp32 rows with the fp32 weight,
multiplies by ATen's fp32 SiLU of the gate and casts back to bf16. In
backward it runs ATen's elementwise gradients of the cast, the product and the
SiLU, then that RMSNorm's input and weight gradients. These kernels do the
whole forward in one pass and the backward in one pass plus the weight
gradient's final sum, with every rounding native makes:

- RMSNorm rows of V = 128 fp32, in the fused kernel's order
  (``kernels/triton/rmsnorm_order.py``): 16-byte vectors (4 fp32), 16 lanes
  per row; lane ``c`` holds vectors ``c`` and ``c + 16`` (columns ``4 c + e``
  and ``64 + 4 c + e``), adds an fp32 fma chain over them, and the lanes
  combine by halving tree. ``rstd = rsqrt.approx.ftz(div.rn(s, V) + eps)``;
  ``y = (x * rstd) * w``.
- ATen's SiLU: ``g / (1 + exp(-g))`` with CUDA's ``expf`` and IEEE
  division. ``out = bf16(y * silu(g))``.
- Backward: ``dn = dy * silu(g)`` and ``ds = dy * y`` (the product's
  gradients); ATen's SiLU backward, with ``s = 1 / (1 + exp(-g))``,
  ``grad_gate = bf16((ds * s) * fma(g, 1 - s, 1))`` (nvcc contracts
  ``1 + g * (1 - s)``); the norm's input gradient over the same lanes,
  ``s = fma(x * rstd, dn * w, s)``, ``mean = div.rn(s, V)``,
  ``grad_x = bf16(fma(-(x * rstd), mean, dn * w) * rstd)``.
- Weight gradient: the fused kernel's (``rmsnorm_order``): a persistent grid
  of ``min(M, 16 * SMs)`` programs over the M = T * H rows; program ``b``
  walks 8-row tiles ``b``, ``b + programs``, ...; each of its 8 row slots
  accumulates ``fma(dn, x * rstd, acc)`` over its rows, and the slots add in
  order 0..7 into the program's partial. ``reduce_rows_kernel`` sums the
  partials per column; ``grad_weight`` is that, cast to the weight's dtype.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from torchtitan_kernels.kernels.triton.exact_div import silu_gate4, silu_gate_bf16
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    reduce_rows_kernel,
    reduce_rows_layout,
    row_sum,
    rsqrt_approx_ftz,
    split4,
    vector_width,
    weight_grad_programs,
)

V = 128  # the head dim every model normalizes (MODEL_DIMS)
_VEC = tl.constexpr(vector_width(4))  # fp32 elements per 16-byte vector
_LANES = tl.constexpr(forward_lanes(V))
# The backward's lanes are the forward's at this width: one row layout, and
# 128 / 16 = 8 rows per tile of the weight gradient.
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
def _over_v(s):
    # div.rn(s, 128): 128 = 2**7, so this multiply rounds the same exact
    # quotient (subnormal, infinite and NaN included)
    return s * 0.0078125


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
def _silu(g):
    # ATen's: g / (1 + exp(-g)), CUDA's expf, IEEE division
    return tl.math.div_rn(g, 1.0 + libdevice.exp(-g))


@triton.jit
def _silu_backward(dy, g):
    # ATen's: dy * s * (1 + g * (1 - s)), s = 1 / (1 + exp(-g)); nvcc
    # contracts the 1 + g * (1 - s)
    one = tl.full(g.shape, 1.0, tl.float32)
    s = tl.math.div_rn(one, 1.0 + libdevice.exp(-g))
    return (dy * s) * tl.fma(g, 1.0 - s, one)


@triton.jit
def _pair_cols():
    # [16, 2]: lane c's bf16 pairs in one half of a row, int32 index 2 c + j
    # (columns 4 c + 2 j and 4 c + 2 j + 1)
    return tl.arange(0, _LANES)[:, None] * 2 + tl.arange(0, 2)[None, :]


@triton.jit
def _unpack(p):
    # int32 holding two bf16 -> (low, high) as fp32
    return (p << 16).to(tl.float32, bitcast=True), (p & -65536).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _chain_pairs(lo, hi, s):
    # s = fma(a, a, s) over a lane's 4 columns of one half, in column order
    lo0, lo1 = tl.split(lo)
    hi0, hi1 = tl.split(hi)
    s = tl.fma(lo0, lo0, s)
    s = tl.fma(hi0, hi0, s)
    s = tl.fma(lo1, lo1, s)
    return tl.fma(hi1, hi1, s)


@triton.jit
def _forward_kernel(
    X, G, W, OUT, RSTD, eps, M, T, H, BM: tl.constexpr, TOKEN_MINOR: tl.constexpr
):
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    if TOKEN_MINOR:
        # x's storage is [H, V, T]: a program takes BM tokens of one head, and
        # its loads run along the tokens. Lane c holds columns 4 c + e of each
        # half (bf16 pairs here lose to that layout's conversions).
        t = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        h = tl.program_id(1).to(tl.int64)
        rows = t * H + h
        rmask = t < T
        cols = _half_cols()
        m3 = rmask[:, None, None]
        xoffs = h * N * T + cols[None, :, :] * T + t[:, None, None]
        offs = rows[:, None, None] * N + cols[None, :, :]
        x0 = tl.load(X + xoffs, mask=m3, other=0.0).to(tl.float32)
        x1 = tl.load(X + xoffs + (N // 2) * T, mask=m3, other=0.0).to(tl.float32)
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
        # out = bf16(((x * rstd) * w) * silu(g)), packed (exact_div)
        out0 = silu_gate4(x0, r3, nw0, g0)
        out1 = silu_gate4(x1, r3, nw1, g1)
        tl.store(OUT + offs, out0.to(OUT.dtype.element_ty), mask=m3)
        tl.store(OUT + offs + N // 2, out1.to(OUT.dtype.element_ty), mask=m3)
    else:
        # Rows of 64 bf16 pairs (int32); lane c holds pairs 2 c + j of each half.
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        rmask = rows < M
        pc = _pair_cols()
        m3 = rmask[:, None, None]
        offs = rows[:, None, None] * P + pc[None, :, :]
        X2 = X.to(tl.pointer_type(tl.int32))
        G2 = G.to(tl.pointer_type(tl.int32))
        O2 = OUT.to(tl.pointer_type(tl.int32))
        xal, xah = _unpack(tl.load(X2 + offs, mask=m3, other=0))
        xbl, xbh = _unpack(tl.load(X2 + offs + P // 2, mask=m3, other=0))
        ga = tl.load(G2 + offs, mask=m3, other=0)
        gb = tl.load(G2 + offs + P // 2, mask=m3, other=0)
        s = _chain_pairs(xal, xah, tl.zeros([BM, _LANES], tl.float32))
        s = _chain_pairs(xbl, xbh, s)
        rstd = rsqrt_approx_ftz(
            tl.math.div_rn(tl.sum(s, axis=1), tl.full([BM], N, tl.float32)) + eps
        )
        tl.store(RSTD + rows, rstd, mask=rmask)
        r3 = rstd[:, None, None]
        wc = (2 * pc)[None, :, :]
        # out = bf16(((x * rstd) * w) * silu(g)) from -((x * rstd) * w)
        oa, ob = silu_gate_bf16(
            (xal * r3) * -tl.load(W + wc).to(tl.float32),
            (xah * r3) * -tl.load(W + wc + 1).to(tl.float32),
            ga,
            (xbl * r3) * -tl.load(W + wc + N // 2).to(tl.float32),
            (xbh * r3) * -tl.load(W + wc + N // 2 + 1).to(tl.float32),
            gb,
        )
        tl.store(O2 + offs, oa, mask=m3)
        tl.store(O2 + offs + P // 2, ob, mask=m3)


@triton.jit
def _rows8(t):
    # t: [8, 128] -> its 8 rows in order
    u = tl.permute(tl.reshape(t, [2, 2, 2, 128]), (3, 0, 1, 2))
    c0, c1 = tl.split(u)
    b00, b01 = tl.split(c0)
    b10, b11 = tl.split(c1)
    r0, r4 = tl.split(b00)
    r2, r6 = tl.split(b01)
    r1, r5 = tl.split(b10)
    r3, r7 = tl.split(b11)
    return r0, r1, r2, r3, r4, r5, r6, r7


@triton.jit
def _backward_kernel(X, G, W, DY, RSTD, DX, DG, PART, M, NPROG):
    # Program b is native's backward block b (see the module docstring).
    N: tl.constexpr = 128
    BM: tl.constexpr = 8
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(W + cols).to(tl.float32)[None, :]
    acc = tl.zeros([BM, N], tl.float32)
    for t in range(pid, tl.cdiv(M, BM), NPROG):
        rows = t.to(tl.int64) * BM + tl.arange(0, BM)
        rmask = rows < M
        m2 = rmask[:, None]
        offs = rows[:, None] * N + cols[None, :]
        x = tl.load(X + offs, mask=m2, other=0.0).to(tl.float32)
        g = tl.load(G + offs, mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=m2, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)[:, None]
        xh = x * rstd
        dn = dy * _silu(g)
        ds = dy * (xh * w)
        tl.store(DG + offs, _silu_backward(ds, g).to(DG.dtype.element_ty), mask=m2)
        wdy = dn * w
        mean = _over_v(_row_dot(xh, wdy, BM))
        dx = tl.fma(-xh, mean[:, None], wdy) * rstd
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=m2)
        # Rows past M add fma(0, 0, acc) == acc (acc starts at +0 and stays
        # off -0).
        acc = tl.fma(dn, xh, acc)
    r0, r1, r2, r3, r4, r5, r6, r7 = _rows8(acc)
    partial = ((((((r0 + r1) + r2) + r3) + r4) + r5) + r6) + r7
    tl.store(PART + pid.to(tl.int64) * N + cols, partial)


# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own.
_LAUNCH = dict(enable_fp_fusion=False)


def covers(x_THV, gate_THV, weight_V) -> bool:
    """Whether these kernels take the inputs: bf16 x and gate of one shape
    [T, H, 128] with at least one row, x contiguous or token-minor (storage
    [H, V, T]), and a bf16 or fp32 weight [128]. Native's bits for other x
    layouts aren't checked."""
    return (
        x_THV.dtype == torch.bfloat16
        and gate_THV.dtype == torch.bfloat16
        and weight_V.dtype in (torch.bfloat16, torch.float32)
        and x_THV.dim() == 3
        and x_THV.shape == gate_THV.shape
        and x_THV.shape[-1] == V
        and tuple(weight_V.shape) == (V,)
        and x_THV.numel() > 0
        and (x_THV.is_contiguous() or x_THV.permute(1, 2, 0).is_contiguous())
    )


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    T, H, _ = x_THV.shape
    token_minor = not x_THV.is_contiguous()
    gate_MV = gate_THV.contiguous().view(-1, V)
    weight_V = weight_V.contiguous()
    num_rows = gate_MV.shape[0]
    out_MV = torch.empty_like(gate_MV)
    rstd_M = torch.empty(num_rows, device=gate_MV.device, dtype=torch.float32)
    # Rows don't interact in the forward: any block of rows.
    block_rows, warps = 16, 4  # tuned for both layouts at 4k and 16k tokens
    grid = (
        (triton.cdiv(T, block_rows), H)
        if token_minor
        else (triton.cdiv(num_rows, block_rows),)
    )
    _forward_kernel[grid](
        x_THV,
        gate_MV,
        weight_V,
        out_MV,
        rstd_M,
        eps,
        num_rows,
        T,
        H,
        BM=block_rows,
        TOKEN_MINOR=token_minor,
        num_warps=warps,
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
    sm_count = torch.cuda.get_device_properties(x_MV.device).multi_processor_count
    blocks = weight_grad_programs(num_rows, V, sm_count)
    partial = torch.empty(blocks, V, device=x_MV.device, dtype=torch.float32)
    _backward_kernel[(blocks,)](
        x_MV,
        gate_MV,
        weight_V,
        grad_MV,
        rstd_M,
        grad_x_MV,
        grad_gate_MV,
        partial,
        num_rows,
        blocks,
        num_warps=4,
        **_LAUNCH,
    )
    grad_weight_V = torch.empty(V, device=x_MV.device, dtype=torch.float32)
    cols, threads = reduce_rows_layout(blocks, V)
    reduce_rows_kernel[(V // cols,)](
        partial,
        grad_weight_V,
        blocks,
        V,
        COLS=cols,
        THREADS=threads,
        num_warps=threads // 32,
        **_LAUNCH,
    )
    return (
        grad_x_MV.view(x_THV.shape),
        grad_gate_MV.view(x_THV.shape),
        grad_weight_V.to(weight_V.dtype),
    )
