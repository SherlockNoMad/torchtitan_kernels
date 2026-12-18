# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``shared_expert_gate`` that match its native reference bit
for bit on the validated environment below.

Native, ``sigmoid(gate_T1) * out_TD`` in bf16, runs two ATen kernels forward:
``s = sigmoid(gate)`` (``1 / (1 + exp(-g))`` in fp32 with CUDA's accurate
``exp`` and IEEE division, rounded to bf16), then ``y = s * out`` (an fp32
product rounded to bf16). Its backward runs four:

- ``out``'s gradient, ``dy * s``;
- the product ``dy * out``, rounded to bf16;
- autograd's sum of it over D (``sum_to_size``), with ATen's reduction,
  into a bf16 ``[T, 1]``;
- ``sigmoid_backward`` of that sum: ``(g * (1 - s)) * s``.

These kernels run the forward as one pointwise pass and the backward as one
pass: each program takes a block of rows, writes their ``out`` gradient, sums
their products in the order of ATen's reduction and applies
``sigmoid_backward``. They recompute ``s`` from the gate rather than save it.

ATen's sum over the last dim of a contiguous bf16 ``[T, D]`` is
``Reduce.cuh``'s, with 8-element vectors: ``row_sum_order``'s 16-bit
``config`` gives each row's threads from T and D (lanes widen to fill the
block below 16 rows, 32 for D < 256, so a row's order depends on T only
there; a block's warps split a row once each thread would add enough
values), and ``lane_chain`` and ``lane_tree`` add a row's values in that
order. Rows long enough that ATen also splits them across CTAs aren't
modeled (``covers``). A ``[T, D]`` whose byte offsets don't fit in 32 bits is
reduced in halves of whole rows, which doesn't change a row's order.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103),
Triton 3.9.0. The elementwise math is CUDA's libdevice; other torch builds can
change the reduction's order.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree


@triton.jit
def _sigmoid(g):
    # ATen's bf16 sigmoid: 1 / (1 + exp(-g)) in fp32, rounded to bf16 (as
    # fp32).
    s = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-g))
    return s.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _forward_kernel(
    GATE, OUT, Y, T, D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    rmask = rows < T
    s = _sigmoid(tl.load(GATE + rows, mask=rmask, other=0.0).to(tl.float32))
    offs = rows.to(tl.int64)[:, None] * D + cols[None, :]
    mask = rmask[:, None] & (cols < D)[None, :]
    x = tl.load(OUT + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + offs, (s[:, None] * x).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _load_chunk(DY, OUT, base, rmask, k, CHUNK: tl.constexpr, D: tl.constexpr):
    # Chunk k of BM rows, [BM, CHUNK]: offsets, mask, dy and out.
    cols = k * CHUNK + tl.arange(0, CHUNK)
    mask = rmask[:, None] & (cols < D)[None, :]
    offs = base + cols[None, :]
    dy = tl.load(DY + offs, mask=mask, other=0.0)
    return offs, mask, dy, tl.load(OUT + offs, mask=mask, other=0.0)


@triton.jit
def _chunk_step(GRAD_OUT, offs, mask, dy, x, s, acc):
    # Writes a chunk's out gradient, dy * s, and adds bf16(dy * out) into
    # the accumulators.
    dy = dy.to(tl.float32)
    tl.store(
        GRAD_OUT + offs, (dy * s[:, None]).to(GRAD_OUT.dtype.element_ty), mask=mask
    )
    return acc + (dy * x.to(tl.float32)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _backward_kernel(
    GATE,
    OUT,
    DY,
    GRAD_GATE,
    GRAD_OUT,
    T,
    D: tl.constexpr,
    BM: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
    GROUP: tl.constexpr,
):
    # BM rows: their out gradient, and their gate gradient from the sum of
    # bf16(dy * out) over the row in ATen's order (row_sum_order's config:
    # LANES threads per row, WARPS warps splitting it). Chunk k is each row's
    # vectors k n .. k n + n - 1 (n = LANES), [BM, n * 8], one per thread of
    # the row, added in order. Each step loads GROUP chunks (1, 2 or 4)
    # before it writes any: a load can't move above a store the compiler
    # can't prove disjoint, and would wait out each chunk's memory latency in
    # turn.
    CHUNK: tl.constexpr = LANES * 8
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < T
    s = _sigmoid(tl.load(GATE + rows, mask=rmask, other=0.0).to(tl.float32))
    base = rows.to(tl.int64)[:, None] * D
    acc = tl.zeros([BM, CHUNK], tl.float32)
    for k in tl.static_range(0, (D + CHUNK - 1) // CHUNK, GROUP):
        o0, m0, d0, x0 = _load_chunk(DY, OUT, base, rmask, k, CHUNK, D)
        if GROUP >= 2:
            o1, m1, d1, x1 = _load_chunk(DY, OUT, base, rmask, k + 1, CHUNK, D)
        if GROUP >= 4:
            o2, m2, d2, x2 = _load_chunk(DY, OUT, base, rmask, k + 2, CHUNK, D)
            o3, m3, d3, x3 = _load_chunk(DY, OUT, base, rmask, k + 3, CHUNK, D)
        acc = _chunk_step(GRAD_OUT, o0, m0, d0, x0, s, acc)
        if GROUP >= 2:
            acc = _chunk_step(GRAD_OUT, o1, m1, d1, x1, s, acc)
        if GROUP >= 4:
            acc = _chunk_step(GRAD_OUT, o2, m2, d2, x2, s, acc)
            acc = _chunk_step(GRAD_OUT, o3, m3, d3, x3, s, acc)
    t = lane_tree(lane_chain(acc, BM, LANES, 8), BM, LANES, WARPS)
    g = t.to(tl.bfloat16).to(tl.float32)
    tl.store(
        GRAD_GATE + rows,
        ((g * (1.0 - s)) * s).to(GRAD_GATE.dtype.element_ty),
        mask=rmask,
    )


def covers(gate_T1: torch.Tensor, out_TD: torch.Tensor) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``gate_T1``
    ``[T, 1]`` and ``out_TD`` ``[T, D]``, T >= 1, D a multiple of 8 from 128
    to 65536 (ATen's sum over D is vectorized, and doesn't split a row across
    CTAs)."""
    if gate_T1.dtype != torch.bfloat16 or out_TD.dtype != torch.bfloat16:
        return False
    if out_TD.dim() != 2 or gate_T1.shape != (out_TD.shape[0], 1):
        return False
    if not (gate_T1.is_contiguous() and out_TD.is_contiguous()):
        return False
    t, d = out_TD.shape
    return row_sum_order.config(t, d, element_size=2) is not None


def forward(gate_T1: torch.Tensor, out_TD: torch.Tensor) -> torch.Tensor:
    """``sigmoid(gate_T1) * out_TD``."""
    t, d = out_TD.shape
    y = torch.empty_like(out_TD)
    # Column blocks: D's largest power-of-2 factor up to 2048, so no lane is
    # masked for the models' D; about 8192 elements per program.
    bd = min(d & -d, 2048)
    bm = max(1, 8192 // bd)
    _forward_kernel[(triton.cdiv(t, bm), d // bd)](
        gate_T1,
        out_TD,
        y,
        t,
        D=d,
        BM=bm,
        BD=bd,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y


def backward(
    gate_T1: torch.Tensor, out_TD: torch.Tensor, grad_TD: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(grad_gate_T1, grad_out_TD)`` from the output's gradient (contiguous)."""
    t, d = out_TD.shape
    grad_gate = torch.empty_like(gate_T1)
    grad_out = torch.empty_like(out_TD)
    lanes, vec, warps = row_sum_order.config(t, d, element_size=2)
    chunks = triton.cdiv(d, lanes * vec)
    # Rows per program: about 2048 elements per chunk.
    bm = max(1, 2048 // (lanes * vec))
    _backward_kernel[(triton.cdiv(t, bm),)](
        gate_T1,
        out_TD,
        grad_TD,
        grad_gate,
        grad_out,
        t,
        D=d,
        BM=bm,
        LANES=lanes,
        WARPS=warps,
        GROUP=next(g for g in (4, 2, 1) if chunks % g == 0),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return grad_gate, grad_out
