# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``qsa_selected_block_scores`` after its GEMM, bit for
bit with native's ops on the validated environment below.

The backend runs native's einsum itself (one cuBLAS GEMM, the same call, so
the same bits) and these kernels replace native's relu, head sum, scale,
gather and mask on its fp32 ``scores_QHG`` (contiguous ``[Q, H, G]``):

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
and without flushing denormals (``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Native's order is a property of torch's
kernels and the compiler they are built with; other torch builds or GPUs can
change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher

# From 64 heads ATen's sum splits them across warps, in another order.
MAX_HEADS = 63

_NEG_INF = tl.constexpr(float("-inf"))
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# The backward's +0 stores per step, and its (head, slot) pairs per step.
_ZERO_BLOCK = 4096
_PAIR_BLOCK = 2048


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


@TritonLauncher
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
def _pairs(GRAD_OUT, BLOCKS, KEEP, q, j0, scale, B, stride_gq, stride_gb, HB, PB):
    """Pairs ``j = h * B + b`` (KEEP's layout) from j0: each head's offset
    into the row, its value ``keep ? (0 + g) * scale : 0``, and whether the
    slot is used. The loads don't depend on each other."""
    j = j0 + tl.arange(0, PB)
    valid = j < HB
    h = j // B
    b = j - h * B
    idx = tl.load(BLOCKS + q * B + b, mask=valid, other=-1)
    keep = tl.load(KEEP + q * HB + j, mask=valid, other=0)
    g = tl.load(GRAD_OUT + q * stride_gq + b * stride_gb, mask=valid, other=0.0)
    return h, idx, tl.where(keep != 0, (0.0 + g) * scale, 0.0), idx >= 0


@TritonLauncher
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
):
    """``GRAD`` (``[Q, H, G]``) row q: +0, then each used slot's value at its
    block, per head. Grid ``(Q,)``."""
    q = tl.program_id(0).to(tl.int64)
    row = GRAD + q * (H * G)
    # The first pairs' loads are in flight while the row's +0 are stored.
    h, idx, v, used = _pairs(
        GRAD_OUT, BLOCKS, KEEP, q, 0, scale, B, stride_gq, stride_gb, H * B, PB
    )
    for i0 in range(0, H * G, ZB):
        i = i0 + tl.arange(0, ZB)
        tl.store(row + i, tl.zeros([ZB], tl.float32), mask=i < H * G)
    # The used slots' blocks overwrite +0 stored by other threads.
    tl.debug_barrier()
    tl.store(row + h * G + idx, v, mask=used)
    for j0 in range(PB, H * B, PB):
        h, idx, v, used = _pairs(
            GRAD_OUT, BLOCKS, KEEP, q, j0, scale, B, stride_gq, stride_gb, H * B, PB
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
    bb = min(next_power_of_2(num_selected), 256)
    _forward_kernel[(num_queries, cdiv(num_selected, bb))](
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
    """The scores' gradient, contiguous ``[Q, H, G]`` fp32 as native's."""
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
        PB=min(next_power_of_2(num_heads * num_selected), _PAIR_BLOCK),
        num_warps=8,
        **_OPTIONS,
    )
    return grad_QHG
