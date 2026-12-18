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

from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    reduce_rows_kernel,
    reduce_rows_layout,
    row_sum,
    rsqrt_approx_ftz,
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
def _forward_kernel(X, G, W, OUT, RSTD, eps, M, BM: tl.constexpr):
    N: tl.constexpr = 128
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = tl.arange(0, N)
    m2 = rmask[:, None]
    offs = rows[:, None] * N + cols[None, :]
    x = tl.load(X + offs, mask=m2, other=0.0).to(tl.float32)
    rstd = rsqrt_approx_ftz(
        tl.math.div_rn(_row_dot(x, x, BM), tl.full([BM], N, tl.float32)) + eps
    )
    tl.store(RSTD + rows, rstd, mask=rmask)
    g = tl.load(G + offs, mask=m2, other=0.0).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)[None, :]
    y = (x * rstd[:, None]) * w
    tl.store(OUT + offs, (y * _silu(g)).to(OUT.dtype.element_ty), mask=m2)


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
        mean = tl.math.div_rn(_row_dot(xh, wdy, BM), tl.full([BM], N, tl.float32))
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


def check_inputs(x_THV, gate_THV, weight_V):
    """Raise ``ValueError`` for inputs these kernels don't take."""
    if x_THV.dtype != torch.bfloat16 or gate_THV.dtype != torch.bfloat16:
        raise ValueError(
            f"triton silu_gated_rmsnorm takes bf16 x and gate, got "
            f"{x_THV.dtype} and {gate_THV.dtype}"
        )
    if weight_V.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"triton silu_gated_rmsnorm takes a bf16 or fp32 weight, got "
            f"{weight_V.dtype}"
        )
    if x_THV.shape != gate_THV.shape or x_THV.shape[-1] != V:
        raise ValueError(
            f"triton silu_gated_rmsnorm takes x and gate of one shape with "
            f"V = {V}, got {tuple(x_THV.shape)} and {tuple(gate_THV.shape)}"
        )
    if tuple(weight_V.shape) != (V,):
        raise ValueError(
            f"triton silu_gated_rmsnorm takes a [{V}] weight, got "
            f"{tuple(weight_V.shape)}"
        )


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    x_MV = x_THV.contiguous().view(-1, V)
    gate_MV = gate_THV.contiguous().view(-1, V)
    weight_V = weight_V.contiguous()
    num_rows = x_MV.shape[0]
    out_MV = torch.empty_like(x_MV)
    rstd_M = torch.empty(num_rows, device=x_MV.device, dtype=torch.float32)
    # Rows don't interact in the forward: any block of rows (tuned at 64k
    # tokens).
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
