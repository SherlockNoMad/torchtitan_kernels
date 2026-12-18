# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The summation order of torch's fused RMSNorm (``torch._native``'s CuTe-DSL
kernel), as Triton helpers, for kernels that must be bitwise with an op whose
native runs it.

Each row (the normalized dims) is split into 16-byte vectors: 8 elements in
bf16, 4 in fp32 (``vector_width``). ``L`` lanes share a row
(``forward_lanes``, ``backward_lanes``), and lane ``c`` holds vectors
``c, c + L, c + 2 L, ...``. A kernel loads a block of ``BM`` rows as
``[BM, L, V]`` per group of ``L`` vectors, at columns
``(k * L + lane) * V + e`` for ``k`` in ``range(cdiv(D, V * L))``, and:

- per lane, adds a sequential fp32 fma chain from +0 over its vectors in
  order, the ``V`` elements of each in order (``fma_chain``):
  ``s = fma(a, b, s)``, with ``(a, b) = (x, x)`` forward and
  ``(x * rstd, dy * weight)`` (``dy`` without a weight) for the input
  gradient's dot product;
- combines the lanes of a warp by butterfly (offsets 16, 8, .., 1, each step
  ``s + s[lane ^ offset]``), which is a halving tree, then the warps' sums
  by another halving tree (``row_sum``);
- forward: ``rstd = rsqrt.approx.ftz(div.rn(s, D) + eps)``
  (``rsqrt_approx_ftz``, ``tl.math.div_rn``), ``y = (x * rstd) * weight``;
- input gradient: ``mean = div.rn(s, D)``,
  ``dx = (dy * weight - (x * rstd) * mean) * rstd``, where the kernel's
  compiler contracts one multiply into the subtraction: without a weight it
  folds ``(x * rstd) * mean`` (``fma(-(x * rstd), mean, dy) * rstd``); with
  one, which depends on the compiled kernel (see the per-op kernels).

The lane counts depend only on D and the element size, never on the number
of rows, and the launch shape (rows per program, warps) doesn't change the
order. Measured on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0; other torch builds, cutlass-dsl
versions or GPUs can change it. A weight gradient that native's autograd
computes is best left to the same ATen reduction (``sum_to_size`` on the same
product), which matches at every row count without reproducing it. One that
the fused kernel computes (its weight's gradient) depends on the row count
and the GPU's SM count:

- a persistent grid of ``weight_grad_programs`` programs; program ``b``
  walks row tiles ``b, b + programs, ...`` (a tile is as many rows as the
  backward's 128 threads hold, ``128 / backward_lanes`` for rows up to 512);
  each row slot of the tile adds ``fma(dy, x * rstd, acc)`` from +0 over its
  tiles, and the slots add in order into the program's fp32 partial;
- ``reduce_rows_kernel`` then sums the partials per column, in the layout
  ``reduce_rows_layout`` gives, and the weight gradient is that sum cast to
  the weight's dtype.

These rules are torch's (``torch._native``'s norm kernels and its CuTe-DSL
row reduction); they're checked bitwise at 128-wide fp32 rows
(``sigmoid_gated_rmsnorm``, ``silu_gated_rmsnorm``).
"""

import triton
import triton.language as tl

_VECTOR_BYTES = 16


def vector_width(element_size: int) -> int:
    """Elements per 16-byte vector: 8 for bf16, 4 for fp32."""
    return _VECTOR_BYTES // element_size


def forward_lanes(row_width: int) -> int:
    """Lanes per row of ``row_width`` elements in the forward."""
    for limit, lanes in ((64, 8), (128, 16), (3072, 32), (6144, 64)):
        if row_width <= limit:
            return lanes
    return 128


def backward_lanes(row_width: int, element_size: int) -> int:
    """Lanes per row in the input gradient (rows up to 48 KiB; larger ones use
    a CTA cluster, not modeled)."""
    for limit, lanes in ((64, 8), (128, 16), (256, 32), (512, 64)):
        if row_width <= limit:
            return lanes
    return 256 if row_width * element_size > 16 * 1024 else 128


def weight_grad_programs(num_rows: int, row_width: int, sm_count: int) -> int:
    """Programs of the fused kernel's persistent weight-gradient grid."""
    for limit, per_sm in ((256, 16), (1024, 8), (2048, 4)):
        if row_width <= limit:
            return min(num_rows, sm_count * per_sm)
    return min(num_rows, sm_count * 2)


def reduce_rows_layout(programs: int, row_width: int) -> tuple[int, int]:
    """``(columns, threads)`` per program of ``reduce_rows_kernel``, for the
    partials of ``programs`` programs."""
    if programs <= 32:
        return 32, 128
    for limit, columns in ((1024, 4), (4096, 8)):
        if row_width <= limit:
            return columns, 256
    return 16, 256


@triton.jit
def reduce_rows_kernel(PART, DW, NB, N, COLS: tl.constexpr, THREADS: tl.constexpr):
    """``DW[n]`` = the sum of the fp32 partials ``PART[b, n]`` over ``b <
    NB``, in the fused kernel's order; ``COLS`` columns per program, launched
    with ``THREADS // 32`` warps (``reduce_rows_layout``). Thread ``32 w + g
    COLS + c`` adds rows ``(32 / COLS) w + g + k (THREADS / COLS)`` of column
    ``c`` in order from +0; a warp's ``g`` then combine by butterfly (offsets
    ``COLS, 2 COLS, ..``, adjacent pairs first), and the warps' sums add in
    order."""
    G: tl.constexpr = THREADS // COLS
    NWARP: tl.constexpr = THREADS // 32
    GPW: tl.constexpr = 32 // COLS
    c = tl.program_id(0) * COLS + tl.arange(0, COLS)
    cmask = c < N
    r0 = tl.arange(0, G)
    acc = tl.zeros([G, COLS], tl.float32)
    for k in range(0, tl.cdiv(NB, G)):
        rows = r0 + k * G
        m = (rows < NB)[:, None] & cmask[None, :]
        acc += tl.load(
            PART + rows.to(tl.int64)[:, None] * N + c[None, :], mask=m, other=0.0
        )
    s = tl.reshape(acc, [NWARP, GPW, COLS])
    if GPW >= 2:
        s = tl.sum(tl.reshape(s, [NWARP, GPW // 2, 2, COLS]), axis=2)
    if GPW >= 4:
        s = tl.sum(tl.reshape(s, [NWARP, GPW // 4, 2, COLS]), axis=2)
    if GPW >= 8:
        s = tl.sum(tl.reshape(s, [NWARP, GPW // 8, 2, COLS]), axis=2)
    s = tl.reshape(s, [NWARP, COLS])
    widx = tl.arange(0, NWARP)[:, None]
    out = tl.sum(tl.where(widx == 0, s, 0.0), axis=0)
    for i in tl.static_range(1, NWARP):
        out = out + tl.sum(tl.where(widx == i, s, 0.0), axis=0)
    tl.store(DW + c, out, mask=cmask)


@triton.jit
def split8(t, BM: tl.constexpr, L: tl.constexpr):
    """``[BM, L, 8]`` -> its 8 columns in order, ``[BM, L]`` each."""
    u = tl.reshape(t, [BM, L, 2, 2, 2])
    c_0, c_1 = tl.split(u)
    b00, b01 = tl.split(c_0)
    b10, b11 = tl.split(c_1)
    e0, e4 = tl.split(b00)
    e2, e6 = tl.split(b01)
    e1, e5 = tl.split(b10)
    e3, e7 = tl.split(b11)
    return e0, e1, e2, e3, e4, e5, e6, e7


@triton.jit
def split4(t, BM: tl.constexpr, L: tl.constexpr):
    """``[BM, L, 4]`` -> its 4 columns in order, ``[BM, L]`` each."""
    u = tl.reshape(t, [BM, L, 2, 2])
    c_0, c_1 = tl.split(u)
    e0, e2 = tl.split(c_0)
    e1, e3 = tl.split(c_1)
    return e0, e1, e2, e3


@triton.jit
def fma_chain(a, b, s, BM: tl.constexpr, L: tl.constexpr, V: tl.constexpr):
    """``s = fma(a_e, b_e, s)`` over the ``V`` (8 or 4) elements of each
    lane's vector, in order; ``a``, ``b`` are ``[BM, L, V]`` fp32, ``s`` is
    ``[BM, L]``."""
    if V == 8:
        a0, a1, a2, a3, a4, a5, a6, a7 = split8(a, BM, L)
        b0, b1, b2, b3, b4, b5, b6, b7 = split8(b, BM, L)
        s = tl.fma(a0, b0, s)
        s = tl.fma(a1, b1, s)
        s = tl.fma(a2, b2, s)
        s = tl.fma(a3, b3, s)
        s = tl.fma(a4, b4, s)
        s = tl.fma(a5, b5, s)
        s = tl.fma(a6, b6, s)
        s = tl.fma(a7, b7, s)
    else:
        a0, a1, a2, a3 = split4(a, BM, L)
        b0, b1, b2, b3 = split4(b, BM, L)
        s = tl.fma(a0, b0, s)
        s = tl.fma(a1, b1, s)
        s = tl.fma(a2, b2, s)
        s = tl.fma(a3, b3, s)
    return s


@triton.jit
def _halve(s, BM: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    # one butterfly step in groups of N lanes: lane i gets s[i] + s[i + N/2]
    s = tl.sum(tl.reshape(s, [BM, G, 2, N // 2]), axis=2)
    return tl.reshape(s, [BM, G * (N // 2)])


@triton.jit
def halving_tree(s, BM: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    """``[BM, G * N]`` -> ``[BM, G]``, N a power of 2 up to 512: halving
    steps of N, N / 2, .., 2 in each group of N lanes (lane i gets ``s[i] +
    s[i + N / 2]``). A warp's butterfly is one, and so are ATen's
    ``block_x_reduce`` and ``block_y_reduce``."""
    if N >= 512:
        s = _halve(s, BM, G, 512)
    if N >= 256:
        s = _halve(s, BM, G, 256)
    if N >= 128:
        s = _halve(s, BM, G, 128)
    if N >= 64:
        s = _halve(s, BM, G, 64)
    if N >= 32:
        s = _halve(s, BM, G, 32)
    if N >= 16:
        s = _halve(s, BM, G, 16)
    if N >= 8:
        s = _halve(s, BM, G, 8)
    if N >= 4:
        s = _halve(s, BM, G, 4)
    if N >= 2:
        s = _halve(s, BM, G, 2)
    return s


@triton.jit
def row_sum(s, BM: tl.constexpr, L: tl.constexpr):
    """``[BM, L]`` lane partials -> ``[BM]``: within each warp, then over
    the warps."""
    LANES: tl.constexpr = 32 if L > 32 else L
    W: tl.constexpr = L // LANES
    s = halving_tree(s, BM, W, LANES)
    if W > 1:
        s = halving_tree(s, BM, 1, W)
    return tl.reshape(s, [BM])


@triton.jit
def rsqrt_approx_ftz(v):
    """``rsqrt.approx.ftz.f32``, as the fused RMSNorm's rstd."""
    return tl.inline_asm_elementwise(
        "rsqrt.approx.ftz.f32 $0, $1;",
        "=r,r",
        [v],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
