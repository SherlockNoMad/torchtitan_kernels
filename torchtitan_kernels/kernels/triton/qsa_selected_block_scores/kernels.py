# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``qsa_selected_block_scores``, bit for bit with native's
ops on the validated environment below.

The fused forward (``fused_forward``, the models' inputs: see
``covers_fused``) replaces native's whole forward. Native's einsum is one
cuBLAS SGEMM whose every score, for ``Q * H >= 17``, is a sequential FMA chain
over k from +0: ``s = fma(query[q, h, k], key[g, k], s)`` for k = 0, 1, ...,
K - 1 (verified bit for bit on the target below; from ``Q * H <= 16``
cuBLAS runs a kernel with another order). The fused forward computes only the
B selected blocks' scores, in that order, instead of all G (2.5x fewer FMAs
at G = 1280, B = 512), then the ReLU, head sum, scale, mask and ``keep_QHB``
below, without writing the ``[Q, H, G]`` scores:

- One program per 64 slots of a query, one warp: each thread holds 2 slots
  (32 apart) x 4 heads accumulators.
- The slots' key rows are gathered 32 columns at a time by ``cp.async`` into
  a double-buffered shared tile whose 16-byte chunks are XOR-swizzled by
  row, so the load of a thread's whole row segment hits distinct banks;
  chunk c + 1 loads while chunk c computes.
- The query's ``[H, K]`` row is staged once as ``[K, H]``: each k reads its 4
  heads as one broadcast 16-byte load.
- A query's unused slots (-1) trail its used ones, so a program whose first
  slot is unused has none: it writes -inf and ``keep`` 0.

The backward of the fused forward is the backward below, then native's
einsum backward as native's autograd runs it: the same two ``mm`` calls (the
same cuBLAS kernels, bits and strides).

On other inputs the backend runs native's einsum itself (one cuBLAS GEMM,
the same call, so the same bits) and these kernels replace native's relu,
head sum, scale, gather and mask on its fp32 ``scores_QHG`` (contiguous
``[Q, H, G]``):

- Forward: each slot reads its block's H scores and adds their ReLUs in the
  order of ATen's sum over dim 1 (Reduce.cuh) for H < 64: one thread per
  output, 4 accumulators from +0, accumulator i adding heads i, i + 4,
  i + 8, ... in order, then ``((a0 + a1) + a2) + a3``. (From H = 64 ATen
  splits the heads across warps, in another order.) Then ``* scale``, and
  -inf in unused slots. It also writes ``keep_QHB``: whether each head's
  score passes the ReLU's backward, ``!(score <= 0)``, for the backward.
- Backward: native's gradient of the scores is ``(relu <= 0) ? 0 : S *
  scale``, where ``S`` is the gather's backward, a scatter-add of the masked
  tangent into zeros: ``+0 + g`` at a used slot's block, +0 elsewhere
  (unused slots add exact zeros into block 0). With ``scale`` in (0, fp32
  max], ``+0 * scale`` is +0, so a query's program writes +0 over its row,
  then, after a barrier, ``keep ? (0 + g) * scale : 0`` at its used slots'
  blocks. It never reads the scores. Autograd then runs native's einsum
  backward on that gradient.

``relu <= 0`` is ``score <= 0``: both hold for scores <= 0 (either zero) and
fail for NaN. The ReLU keeps NaN (``where(x < 0, 0, x)``), as ATen's
clamp_min does; the sign of a zero ReLU doesn't matter, since every sum
starts from +0.

Kernels are compiled without fp contraction (``enable_fp_fusion=False``)
and without flushing denormals (``enable_reflect_ftz=False``); the fused
forward's chain is explicit ``fma``.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Native's order is a property of torch's
kernels and the compiler they are built with; other torch builds or GPUs can
change it.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

# From 64 heads ATen's sum splits them across warps, in another order.
MAX_HEADS = 63

_NEG_INF = tl.constexpr(float("-inf"))
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
_FP32_MIN_NORMAL = tl.constexpr(2.0**-126)
# The backward's +0 stores per step, and its (head, slot) pairs per step.
_ZERO_BLOCK = 4096
_PAIR_BLOCK = 2048
# The fused forward: slots per program (one warp, 2 per thread), and key
# columns per shared tile (128 bytes per row).
_FUSED_SLOTS = 64
_FUSED_COLUMNS = 32
# The head dims it takes: powers of two (its tiles' shapes) from one key tile
# up to 256, where native's SGEMM was verified a sequential FMA chain.
_FUSED_HEAD_DIMS = (32, 64, 128, 256)


def covers(query_QHK, key_GK, blocks_QB, *, scale: float) -> bool:
    """Whether these kernels take the inputs: contiguous fp32 ``[Q, H, K]``
    query and ``[G, K]`` key and int64 ``[Q, B]`` blocks, with Q, B >= 1,
    G >= 2 (ATen sums a ``[Q, H, 1]`` as contiguous rows, in another order),
    H <= MAX_HEADS, a query's ``H * G`` and ``H * B`` in int32 (the kernels'
    offsets within a row), and ``scale`` in (0, fp32 max] (so ``+0 * scale``
    is +0)."""
    if (query_QHK.dim(), key_GK.dim(), blocks_QB.dim()) != (3, 2, 2):
        return False
    num_queries, num_heads, head_dim = query_QHK.shape
    num_candidates, num_selected = key_GK.shape[0], blocks_QB.shape[1]
    return (
        query_QHK.dtype == torch.float32
        and key_GK.dtype == torch.float32
        and blocks_QB.dtype == torch.int64
        and key_GK.shape[1] == head_dim
        and blocks_QB.shape[0] == num_queries
        and num_queries >= 1
        and num_selected >= 1
        and 1 <= num_heads <= MAX_HEADS
        and num_candidates >= 2
        and num_heads * num_candidates < 2**31
        and num_heads * num_selected < 2**31
        and query_QHK.is_contiguous()
        and key_GK.is_contiguous()
        and blocks_QB.is_contiguous()
        and 0 < scale <= torch.finfo(torch.float32).max
    )


def covers_fused(query_QHK, key_GK, blocks_QB, *, scale: float) -> bool:
    """Whether the fused forward takes the inputs: the ones ``covers`` takes,
    with H = 4 (the models'), K in {32, 64, 128, 256} (a power of two, at
    least one key tile, and where native's SGEMM was verified a sequential FMA
    chain) and ``Q * H >= 17`` (from 16 rows cuBLAS sums in another order)."""
    if not covers(query_QHK, key_GK, blocks_QB, scale=scale):
        return False
    num_queries, num_heads, head_dim = query_QHK.shape
    return (
        num_heads == 4
        and head_dim in _FUSED_HEAD_DIMS
        and num_queries * num_heads >= 17
    )


@triton.jit
def _relu(x):
    """ATen's relu (clamp_min(x, 0)): keeps NaN."""
    return tl.where(x < 0, 0.0, x)


@triton.jit
def _head(ptr, KEEP, h, G, B, bmask):
    """Head h's score at each slot's block; stores whether it passes the
    ReLU's backward."""
    x = tl.load(ptr + h * G, mask=bmask, other=0.0)
    tl.store(KEEP + h * B, (~(x <= 0)).to(tl.int8), mask=bmask)
    return _relu(x)


@triton.jit
def _forward_kernel(
    SCORES,
    BLOCKS,
    OUT,
    KEEP,
    scale,
    G,
    B,
    H: tl.constexpr,
    BB: tl.constexpr,
):
    """``OUT[q, b]`` and ``KEEP[q, :, b]`` for BB slots of query q. Grid
    ``(Q, cdiv(B, BB))``."""
    q = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1) * BB + tl.arange(0, BB)
    bmask = b < B
    idx = tl.load(BLOCKS + q * B + b, mask=bmask, other=-1)
    ptr = SCORES + q * (H * G) + tl.maximum(idx, 0)
    keep = KEEP + q * (H * B) + b
    a0 = tl.zeros([BB], tl.float32)
    a1 = tl.zeros([BB], tl.float32)
    a2 = tl.zeros([BB], tl.float32)
    a3 = tl.zeros([BB], tl.float32)
    for h in tl.static_range(0, H, 4):
        a0 += _head(ptr, keep, h, G, B, bmask)
        if h + 1 < H:
            a1 += _head(ptr, keep, h + 1, G, B, bmask)
        if h + 2 < H:
            a2 += _head(ptr, keep, h + 2, G, B, bmask)
        if h + 3 < H:
            a3 += _head(ptr, keep, h + 3, G, B, bmask)
    s = ((a0 + a1) + a2) + a3
    tl.store(OUT + q * B + b, tl.where(idx < 0, _NEG_INF, s * scale), mask=bmask)


@triton.jit
def _pairs(GRAD_OUT, BLOCKS, KEEP, q, j0, scale, B, stride_gq, stride_gb, HB, PB, FTZ):
    """Pairs ``j = h * B + b`` (KEEP's layout) from j0: each head's offset
    into the row, its value ``keep ? (0 + g) * scale : 0``, and whether the
    slot is used; with FTZ, a subnormal g adds +0 (see ``backward``). The
    loads don't depend on each other."""
    j = j0 + tl.arange(0, PB)
    valid = j < HB
    h = j // B
    b = j - h * B
    idx = tl.load(BLOCKS + q * B + b, mask=valid, other=-1)
    keep = tl.load(KEEP + q * HB + j, mask=valid, other=0)
    g = tl.load(GRAD_OUT + q * stride_gq + b * stride_gb, mask=valid, other=0.0)
    if FTZ:
        # NaN fails the comparison and passes.
        g = tl.where(tl.abs(g) < _FP32_MIN_NORMAL, 0.0, g)
    return h, idx, tl.where(keep != 0, (0.0 + g) * scale, 0.0), idx >= 0


@triton.jit
def _backward_kernel(
    GRAD_OUT,
    BLOCKS,
    KEEP,
    GRAD,
    scale,
    G,
    B,
    stride_gq,
    stride_gb,
    H: tl.constexpr,
    ZB: tl.constexpr,
    PB: tl.constexpr,
    FTZ: tl.constexpr,
):
    """``GRAD`` (``[Q, H, G]``) row q: +0, then each used slot's value at its
    block, per head. Grid ``(Q,)``."""
    q = tl.program_id(0).to(tl.int64)
    row = GRAD + q * (H * G)
    # The first pairs' loads are in flight while the row's +0 are stored.
    h, idx, v, used = _pairs(
        GRAD_OUT, BLOCKS, KEEP, q, 0, scale, B, stride_gq, stride_gb, H * B, PB, FTZ
    )
    for i0 in range(0, H * G, ZB):
        i = i0 + tl.arange(0, ZB)
        tl.store(row + i, tl.zeros([ZB], tl.float32), mask=i < H * G)
    # The used slots' blocks overwrite +0 stored by other threads.
    tl.debug_barrier()
    tl.store(row + h * G + idx, v, mask=used)
    for j0 in range(PB, H * B, PB):
        h, idx, v, used = _pairs(
            GRAD_OUT,
            BLOCKS,
            KEEP,
            q,
            j0,
            scale,
            B,
            stride_gq,
            stride_gb,
            H * B,
            PB,
            FTZ,
        )
        tl.store(row + h * G + idx, v, mask=used)


def forward(scores_QHG: torch.Tensor, blocks_QB: torch.Tensor, *, scale: float):
    """``(scores_QB, keep_QHB)``: the selected blocks' scores (fp32), and
    whether each head passes the ReLU's backward there (int8)."""
    assert scores_QHG.is_contiguous() and blocks_QB.is_contiguous()
    num_queries, num_heads, num_candidates = scores_QHG.shape
    num_selected = blocks_QB.shape[1]
    out_QB = scores_QHG.new_empty(num_queries, num_selected)
    keep_QHB = torch.empty(
        num_queries,
        num_heads,
        num_selected,
        device=scores_QHG.device,
        dtype=torch.int8,
    )
    bb = min(triton.next_power_of_2(num_selected), 256)
    _forward_kernel[(num_queries, triton.cdiv(num_selected, bb))](
        scores_QHG,
        blocks_QB,
        out_QB,
        keep_QHB,
        scale,
        num_candidates,
        num_selected,
        H=num_heads,
        BB=bb,
        num_warps=4,
        **_OPTIONS,
    )
    return out_QB, keep_QHB


def backward(
    grad_QB: torch.Tensor,
    blocks_QB: torch.Tensor,
    keep_QHB: torch.Tensor,
    *,
    num_candidates: int,
    scale: float,
) -> torch.Tensor:
    """The scores' gradient, contiguous ``[Q, H, G]`` fp32 as native's.

    Native's gather backward is a scatter-add into zeros. Outside
    deterministic mode it adds with fp32 atomics, which flush subnormal
    inputs to zero (``red.add.f32``), so a subnormal tangent adds +0; in
    deterministic mode it adds without atomics and keeps it. The kernel
    reads the mode when the backward runs, as native's dispatch does."""
    num_queries, num_heads, num_selected = keep_QHB.shape
    grad_QHG = grad_QB.new_empty(num_queries, num_heads, num_candidates)
    _backward_kernel[(num_queries,)](
        grad_QB,
        blocks_QB,
        keep_QHB,
        grad_QHG,
        scale,
        num_candidates,
        num_selected,
        grad_QB.stride(0),
        grad_QB.stride(1),
        H=num_heads,
        ZB=_ZERO_BLOCK,
        PB=min(triton.next_power_of_2(num_heads * num_selected), _PAIR_BLOCK),
        FTZ=not torch.are_deterministic_algorithms_enabled(),
        num_warps=8,
        **_OPTIONS,
    )
    return grad_QHG


@gluon.jit
def _gl_relu(x):
    """ATen's relu (clamp_min(x, 0)): keeps NaN."""
    return gl.where(x < 0, 0.0, x)


@gluon.jit
def _halves(x):
    """``[R, 2n]`` -> its columns ``0..n-1`` and ``n..2n-1``; in registers when
    each thread holds whole rows."""
    R: gl.constexpr = x.shape[0]
    N: gl.constexpr = x.shape[1] // 2
    return gl.split(gl.permute(gl.reshape(x, [R, 2, N]), [0, 2, 1]))


@gluon.jit
def _fma_column(acc, key_R, query_smem, k, acc_l: gl.constexpr):
    """``acc[r, h] = fma(key[r, k], query[h, k], acc[r, h])``: one step of the
    chain; the H query values are one broadcast load."""
    query_1H = query_smem.index(k).load(acc_l)
    key_R = gl.convert_layout(key_R, gl.SliceLayout(1, acc_l))
    return gl.fma(gl.expand_dims(key_R, 1), query_1H, acc)


@gluon.jit
def _fma_columns2(acc, key_R2, query_smem, k, acc_l: gl.constexpr):
    a, b = gl.split(key_R2)
    acc = _fma_column(acc, a, query_smem, k, acc_l)
    return _fma_column(acc, b, query_smem, k + 1, acc_l)


@gluon.jit
def _fma_columns4(acc, key_R4, query_smem, k, acc_l: gl.constexpr):
    a, b = _halves(key_R4)
    acc = _fma_columns2(acc, a, query_smem, k, acc_l)
    return _fma_columns2(acc, b, query_smem, k + 2, acc_l)


@gluon.jit
def _fma_columns8(acc, key_R8, query_smem, k, acc_l: gl.constexpr):
    a, b = _halves(key_R8)
    acc = _fma_columns4(acc, a, query_smem, k, acc_l)
    return _fma_columns4(acc, b, query_smem, k + 4, acc_l)


@gluon.jit
def _fma_columns16(acc, key_R16, query_smem, k, acc_l: gl.constexpr):
    a, b = _halves(key_R16)
    acc = _fma_columns8(acc, a, query_smem, k, acc_l)
    return _fma_columns8(acc, b, query_smem, k + 8, acc_l)


@gluon.jit
def _fma_columns32(acc, key_R32, query_smem, k, acc_l: gl.constexpr):
    """32 steps of the chain, columns k, k + 1, ..., k + 31 in order."""
    a, b = _halves(key_R32)
    acc = _fma_columns16(acc, a, query_smem, k, acc_l)
    return _fma_columns16(acc, b, query_smem, k + 16, acc_l)


@gluon.jit
def _fused_forward_kernel(
    QUERY,
    KEY,
    BLOCKS,
    OUT,
    KEEP,
    scale,
    B,
    H: gl.constexpr,
    K: gl.constexpr,
    BB: gl.constexpr,
    KC: gl.constexpr,
):
    """``OUT[q, b]`` and ``KEEP[q, :, b]`` for BB slots of query q, from the
    query and the slots' key rows. Grid ``(Q, cdiv(B, BB))``, one warp; H = 4,
    KC = 32."""
    NW: gl.constexpr = gl.num_warps()
    # Row r of the tile is thread r % (32 * NW)'s: each thread's rows are
    # 32 * NW apart, so 8 consecutive threads read 8 consecutive rows.
    acc_l: gl.constexpr = gl.BlockedLayout([1, H], [32, 1], [NW, 1], [1, 0])
    row_l: gl.constexpr = gl.BlockedLayout([1, KC], [32, 1], [NW, 1], [1, 0])
    # Gathering the key rows: KC // 4 threads x 16 bytes per row.
    copy_l: gl.constexpr = gl.BlockedLayout(
        [1, 4], [32 // (KC // 4), KC // 4], [NW, 1], [1, 0]
    )
    # 16-byte chunks XOR-swizzled by row (mod KC // 4).
    key_smem_l: gl.constexpr = gl.SwizzledSharedLayout(4, 1, KC // 4, [1, 0])
    query_smem_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    slot_l: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])

    q = gl.program_id(0).to(gl.int64)
    b0 = gl.program_id(1) * BB
    if gl.load(BLOCKS + q * B + b0) < 0:
        # No used slot (they trail the used ones): -inf, and keep 0 (the
        # backward reads keep only at used slots).
        b = b0 + gl.arange(0, BB, layout=slot_l)
        bmask = b < B
        gl.store(
            OUT + q * B + b, gl.full([BB], _NEG_INF, gl.float32, slot_l), mask=bmask
        )
        for h in gl.static_range(H):
            gl.store(
                KEEP + q * (H * B) + h * B + b,
                gl.zeros([BB], gl.int8, slot_l),
                mask=bmask,
            )
        return

    # The slots' key rows, chunk 0 in flight while the query is staged.
    bc = b0 + gl.arange(0, BB, layout=gl.SliceLayout(1, copy_l))
    idx_c = gl.load(BLOCKS + q * B + bc, mask=bc < B, other=-1)
    cols = gl.expand_dims(gl.arange(0, KC, layout=gl.SliceLayout(0, copy_l)), 0)
    src = KEY + gl.expand_dims(gl.maximum(idx_c, 0).to(gl.int64) * K, 1) + cols
    used = gl.expand_dims(idx_c >= 0, 1) & (cols < KC)
    key_smem = gl.allocate_shared_memory(gl.float32, [2, BB, KC], key_smem_l)
    async_copy.async_load(key_smem.index(0), src, mask=used)
    async_copy.commit_group()

    # query[q] as [K, H]: each thread loads one k's H heads (coalesced across
    # threads per head) and stores them as one 16-byte row.
    query_l: gl.constexpr = gl.BlockedLayout([1, H], [32, 1], [NW, 1], [1, 0])
    kq = gl.expand_dims(gl.arange(0, K, layout=gl.SliceLayout(1, query_l)), 1)
    hq = gl.expand_dims(gl.arange(0, H, layout=gl.SliceLayout(0, query_l)), 0)
    query_smem = gl.allocate_shared_memory(gl.float32, [K, H], query_smem_l)
    query_smem.store(gl.load(QUERY + q * (H * K) + hq * K + kq))
    query_smem = query_smem.reinterpret(gl.float32, [K, 1, H], query_smem_l)

    acc = gl.zeros([BB, H], gl.float32, acc_l)
    for c in gl.static_range(K // KC):
        async_copy.wait_group(0)
        # Chunk c landed for every thread, and every thread is done with the
        # buffer chunk c + 1 goes to.
        gl.barrier()
        if c + 1 < K // KC:
            async_copy.async_load(
                key_smem.index((c + 1) % 2), src + (c + 1) * KC, mask=used
            )
            async_copy.commit_group()
        acc = _fma_columns32(
            acc, key_smem.index(c % 2).load(row_l), query_smem, c * KC, acc_l
        )

    # The heads' scores, then native's ReLU, ATen's head-sum order, scale and
    # mask (as _forward_kernel, H = 4: (((0 + r0) + r1) + r2) + r3).
    s01, s23 = _halves(acc)
    s0, s1 = gl.split(s01)
    s2, s3 = gl.split(s23)
    out_l: gl.constexpr = s0.type.layout
    b = b0 + gl.arange(0, BB, layout=out_l)
    bmask = b < B
    idx = gl.load(BLOCKS + q * B + b, mask=bmask, other=-1)
    keep = KEEP + q * (H * B) + b
    gl.store(keep, (~(s0 <= 0)).to(gl.int8), mask=bmask)
    gl.store(keep + B, (~(s1 <= 0)).to(gl.int8), mask=bmask)
    gl.store(keep + 2 * B, (~(s2 <= 0)).to(gl.int8), mask=bmask)
    gl.store(keep + 3 * B, (~(s3 <= 0)).to(gl.int8), mask=bmask)
    zero = gl.zeros([BB], gl.float32, out_l)
    s = (((zero + _gl_relu(s0)) + (zero + _gl_relu(s1))) + (zero + _gl_relu(s2))) + (
        zero + _gl_relu(s3)
    )
    gl.store(OUT + q * B + b, gl.where(idx < 0, _NEG_INF, s * scale), mask=bmask)


def fused_forward(
    query_QHK: torch.Tensor,
    key_GK: torch.Tensor,
    blocks_QB: torch.Tensor,
    *,
    scale: float,
):
    """``(scores_QB, keep_QHB)`` from the query and key, as ``forward`` from
    native's scores; inputs ``covers_fused`` takes."""
    num_queries, num_heads, head_dim = query_QHK.shape
    num_selected = blocks_QB.shape[1]
    out_QB = query_QHK.new_empty(num_queries, num_selected)
    keep_QHB = torch.empty(
        num_queries, num_heads, num_selected, device=query_QHK.device, dtype=torch.int8
    )
    _fused_forward_kernel[(num_queries, triton.cdiv(num_selected, _FUSED_SLOTS))](
        query_QHK,
        key_GK,
        blocks_QB,
        out_QB,
        keep_QHB,
        scale,
        num_selected,
        H=num_heads,
        K=head_dim,
        BB=_FUSED_SLOTS,
        KC=_FUSED_COLUMNS,
        num_warps=1,
        **_OPTIONS,
    )
    return out_QB, keep_QHB
