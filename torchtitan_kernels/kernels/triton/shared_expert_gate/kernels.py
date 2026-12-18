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

ATen's sum over the last dim of a contiguous bf16 ``[T, D]`` (``Reduce.cuh``
with 8-element vectors, the 16-bit sum's; D a multiple of 8, at least 128)
gives each row ``lanes x warps`` threads (``row_sum_layout``, from T and D):

- a block is ``width x height`` threads (512 at most): ``width`` lanes
  along a row, ``min(32, D / 8)`` rounded down to a power of 2, and a row
  per warp, ``height = min(T, 512 / width)`` rounded down to a power of 2;
  with fewer rows than that (T < 16 from D = 256) the lanes widen to fill
  the block, ``width = min(D / 8, 512 / height)``, again a power of 2;
- if each thread would still add ``min(16 height, 256)`` values or more,
  the block's ``height`` warps split one row instead;
- thread ``t = lane + lanes * warp`` adds vectors ``t, t + n, t + 2 n, ...``
  (``n = lanes * warps``), element i of each into accumulator i, from +0;
- it adds its 8 accumulators in order, ``((a0 + a1) + a2) + ... + a7``;
- the lanes combine by a halving tree (``s[i] += s[i + w / 2]``, ``w`` the
  lanes, down to 1), then the warps by another.

A row's order depends on T only below 16 rows (32 for D < 256); above that
it is the same at every T. Larger rows, where ATen also splits a row across CTAs, aren't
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

from torchtitan_kernels.kernels.triton.rmsnorm_order import split8

_VEC = 8  # elements per 16-byte vector of the bf16 product
_MAX_THREADS = 512  # ATen's reduction block size limit
_WARP = 32
_MAX_VALUES_PER_THREAD = 256  # setReduceConfig's max_values_per_thread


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
def _halving_tree(s, BM: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    # [BM, G * N] -> [BM, G]: in each group of N, s[i] += s[i + n / 2] for
    # n = N, N / 2, .., 2 (ATen's block_x_reduce and block_y_reduce).
    if N >= 512:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 256]), axis=2), [BM, G * 256])
    if N >= 256:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 128]), axis=2), [BM, G * 128])
    if N >= 128:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 64]), axis=2), [BM, G * 64])
    if N >= 64:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 32]), axis=2), [BM, G * 32])
    if N >= 32:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 16]), axis=2), [BM, G * 16])
    if N >= 16:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 8]), axis=2), [BM, G * 8])
    if N >= 8:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 4]), axis=2), [BM, G * 4])
    if N >= 4:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 2]), axis=2), [BM, G * 2])
    if N >= 2:
        s = tl.reshape(tl.sum(tl.reshape(s, [BM, G, 2, 1]), axis=2), [BM, G])
    return s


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
    # bf16(dy * out) over the row in ATen's order (module docstring). Chunk k
    # is each row's vectors k n .. k n + n - 1, [BM, n * 8], one per thread
    # of the row, added in order. Each step loads GROUP chunks (1, 2 or 4)
    # before it writes any: a load can't move above a store the compiler
    # can't prove disjoint, and would wait out each chunk's memory latency in
    # turn.
    N: tl.constexpr = LANES * WARPS
    CHUNK: tl.constexpr = N * 8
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
    a0, a1, a2, a3, a4, a5, a6, a7 = split8(tl.reshape(acc, [BM, N, 8]), BM, N)
    t = ((((((a0 + a1) + a2) + a3) + a4) + a5) + a6) + a7
    t = _halving_tree(t, BM, WARPS, LANES)
    t = tl.reshape(_halving_tree(t, BM, 1, WARPS), [BM])
    g = t.to(tl.bfloat16).to(tl.float32)
    tl.store(
        GRAD_GATE + rows,
        ((g * (1.0 - s)) * s).to(GRAD_GATE.dtype.element_ty),
        mask=rmask,
    )


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_sum_layout(t: int, d: int) -> tuple[int, int]:
    """``(lanes, warps)`` per row of ATen's sum over the last dim of a
    contiguous bf16 ``[t, d]`` (Reduce.cuh's setReduceConfig with 8-element
    vectors, d a multiple of 8 and at least 128): ``lanes`` threads of a warp
    and ``warps`` warps share each row."""
    dim0 = d // _VEC
    d0 = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1 = _last_pow2(t) if t < _MAX_THREADS else _MAX_THREADS
    width = min(d0, _WARP)
    height = min(d1, _MAX_THREADS // width)
    width = min(d0, _MAX_THREADS // height)
    per_thread = -(-d // width)
    split = per_thread >= min(height * 16, _MAX_VALUES_PER_THREAD)
    return width, height if split else 1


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
    return t >= 1 and d % _VEC == 0 and 128 <= d <= 65536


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
    lanes, warps = row_sum_layout(t, d)
    n = lanes * warps
    chunks = triton.cdiv(d, n * _VEC)
    # Rows per program: about 2048 elements per chunk.
    bm = max(1, 2048 // (n * _VEC))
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
