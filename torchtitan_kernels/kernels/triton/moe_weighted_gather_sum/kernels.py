# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``moe_weighted_gather_sum`` that match its native
reference bit for bit on the validated environment below.

Native gathers the rows into router order (``rows_TKD``), multiplies them by
the fp32 scores (an fp32 ``[T, K, D]`` product) and sums over K with ATen's
reduction, then casts. That sum runs over a strided dim, so one thread adds
each output's K values: into 4 accumulators from +0 (value k into
accumulator k % 4, in order), then ``((a0 + a1) + a2) + a3``. Autograd's
backward multiplies the fp32 gradient by the scores (rounded to the rows'
dtype) and by the rows (summed over D by ATen's row reduction,
``kernels/triton/row_sum_order.py``, for the scores' gradient), and the
permutation's backward moves each row's gradient to its expert-sorted row.

- forward: one program per token block and column block gathers each
  token's K rows by ``row_of_route_N`` and adds the products in that order.
- backward: one program per block of routes (route r is token r // K) walks
  D in ATen's chunks of ``4 * lanes`` columns, writes each route's gradient
  row to its expert-sorted row, and adds the products ``grad * row`` into
  ``[routes, 4 * lanes]`` accumulators; ``lane_chain`` and ``lane_tree``
  then give the scores' gradient.

Every product and sum rounds as native's does (no fma contraction).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree

# Launch shapes and cache hints, tuned on GB300 at 4k to 64k tokens; they
# don't change the bits.
_FORWARD_BLOCK_D = 512
_FORWARD_WARPS = 2
# The one-warp forward layout: at K >= _NARROW_MIN_K, and at K >=
# _NARROW_FEW_ROUTES_MIN_K up to _NARROW_ROUTES routes (RL decode and prefill
# chunks); 256 columns a program, 128 below _NARROW_PROGRAMS programs.
_NARROW_MIN_K = 16
_NARROW_FEW_ROUTES_MIN_K = 8
_NARROW_ROUTES = 8192
_NARROW_BLOCK_D = 256
_NARROW_PROGRAMS = 2048
# (routes per program, warps) by ATen's lanes per row.
_BACKWARD_LAYOUT = {32: (4, 1), 512: (1, 4)}
# No fma contraction: native multiplies and adds in separate kernels.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _forward_kernel(
    ROUTED,
    SCORES,
    ROWS,
    OUT,
    T,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MASKED: tl.constexpr,
    ROWS_EVICT: tl.constexpr,
):
    # Consecutive programs take consecutive column blocks of the same tokens.
    NUM_COL_BLOCKS: tl.constexpr = (D + BLOCK_D - 1) // BLOCK_D
    pid = tl.program_id(0).to(tl.int64)
    t = (pid // NUM_COL_BLOCKS) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = (pid % NUM_COL_BLOCKS) * BLOCK_D + tl.arange(0, BLOCK_D)
    if MASKED:
        t_mask = t < T
        mask = t_mask[:, None] & (cols < D)[None, :]
        zero = 0
    else:  # the blocks tile T and D exactly
        t_mask = None
        mask = None
        zero = None
    # ATen's accumulators; those past K stay +0 and change no sum (a partial
    # sum from +0 is never -0), so only min(K, 4) are kept.
    a0 = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
    a1 = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
    a2 = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
    a3 = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
    for k in tl.static_range(K):
        route = t * K + k
        # Each column block of the token reads its rows and scores.
        row = tl.load(
            ROWS + route, mask=t_mask, other=zero, eviction_policy="evict_last"
        )
        score = tl.load(
            SCORES + route, mask=t_mask, other=zero, eviction_policy="evict_last"
        )
        x = tl.load(
            ROUTED + row[:, None] * D + cols[None, :],
            mask=mask,
            other=zero,
            eviction_policy=ROWS_EVICT,
        )
        p = x.to(tl.float32) * score[:, None]
        if k % 4 == 0:
            a0 = a0 + p
        elif k % 4 == 1:
            a1 = a1 + p
        elif k % 4 == 2:
            a2 = a2 + p
        else:
            a3 = a3 + p
    out = a0
    if K > 1:
        out = out + a1
    if K > 2:
        out = out + a2
    if K > 3:
        out = out + a3
    out_offs = t[:, None] * D + cols[None, :]
    tl.store(OUT + out_offs, out.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _backward_kernel(
    GRAD,
    ROUTED,
    SCORES,
    ROWS,
    GRAD_ROUTED,
    GRAD_SCORES,
    N,
    D: tl.constexpr,
    K: tl.constexpr,
    ROUTES: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
):
    # ATen's row order: lane l adds element e of vectors l, l + LANES, ...
    # (columns 4 * LANES * c + 4 * l + e of chunk c) into accumulator 4 l + e,
    # from +0; columns past D load 0 and add +0.
    CHUNK: tl.constexpr = 4 * LANES
    r = tl.program_id(0).to(tl.int64) * ROUTES + tl.arange(0, ROUTES)
    r_mask = r < N
    t = r // K
    row = tl.load(ROWS + r, mask=r_mask, other=0)
    score = tl.load(SCORES + r, mask=r_mask, other=0.0)[:, None]
    acc = tl.zeros([ROUTES, CHUNK], tl.float32)
    for c0 in tl.range(0, D, CHUNK):
        cols = c0 + tl.arange(0, CHUNK)
        mask = r_mask[:, None] & (cols < D)[None, :]
        row_offs = row[:, None] * D + cols[None, :]
        g = tl.load(GRAD + t[:, None] * D + cols[None, :], mask=mask, other=0.0)
        g = g.to(tl.float32)
        x = tl.load(ROUTED + row_offs, mask=mask, other=0.0).to(tl.float32)
        acc = acc + g * x
        grad_row = (g * score).to(GRAD_ROUTED.dtype.element_ty)
        tl.store(GRAD_ROUTED + row_offs, grad_row, mask=mask)
    total = lane_tree(lane_chain(acc, ROUTES, LANES, 4), ROUTES, LANES, WARPS)
    tl.store(GRAD_SCORES + r, total, mask=r_mask)


def covers(routed_output_ND, topk_scores_TK, row_of_route_N, output_dtype) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 or fp32
    ``routed_output_ND`` [N, D] with ``output_dtype`` its dtype, contiguous
    fp32 ``topk_scores_TK`` [T, K] with N = T * K >= 16, and contiguous int64
    ``row_of_route_N`` [N], with D a multiple of 4 from 128 to 16384 (where
    ATen's row order for the scores' gradient is ``row_sum_order``'s)."""
    return (
        routed_output_ND.dtype in (torch.bfloat16, torch.float32)
        and output_dtype == routed_output_ND.dtype
        and topk_scores_TK.dtype == torch.float32
        and row_of_route_N.dtype == torch.int64
        and routed_output_ND.dim() == 2
        and topk_scores_TK.dim() == 2
        and routed_output_ND.shape[0] == topk_scores_TK.numel()
        and row_of_route_N.shape == routed_output_ND.shape[:1]
        and routed_output_ND.shape[0] >= row_sum_order.MIN_ROWS
        and row_sum_order.config(
            row_sum_order.MIN_ROWS, routed_output_ND.shape[1], element_size=4
        )
        is not None
        and routed_output_ND.is_contiguous()
        and topk_scores_TK.is_contiguous()
        and row_of_route_N.is_contiguous()
    )


def _forward_layout(n: int, d: int, k: int) -> dict:
    t = n // k
    if k >= _NARROW_MIN_K or (k >= _NARROW_FEW_ROUTES_MIN_K and n <= _NARROW_ROUTES):
        # One warp per program and narrower column blocks: twice the programs
        # or more, each with its K rows' loads in flight (16 bytes a lane
        # from 256 columns); 128 columns when that leaves under
        # _NARROW_PROGRAMS programs (few tokens).
        block_d = _NARROW_BLOCK_D
        if t * triton.cdiv(d, block_d) < _NARROW_PROGRAMS:
            block_d //= 2
        return {
            "BLOCK_T": 1,
            "BLOCK_D": block_d,
            "MASKED": d % block_d != 0,
            "ROWS_EVICT": "evict_first",
            "num_warps": 1,
        }
    # 2 tokens per program at K <= 4 (more loads in flight), else 1. The
    # gathered rows stream with evict_first, except at K = 5 and 6 from 2^30
    # routed elements (about 44k tokens at D = 4096), where the default
    # caching is up to 1% faster and evict_first up to 7% faster below.
    block_t = 2 if k <= 4 else 1
    return dict(
        BLOCK_T=block_t,
        BLOCK_D=_FORWARD_BLOCK_D,
        MASKED=block_t > 1 or d % _FORWARD_BLOCK_D != 0,
        ROWS_EVICT="" if 4 < k <= 6 and n * d >= 2**30 else "evict_first",
        num_warps=_FORWARD_WARPS,
    )


def forward(routed_output_ND, topk_scores_TK, row_of_route_N):
    """``out_TD``, in the dtype of ``routed_output_ND``."""
    t, k = topk_scores_TK.shape
    d = routed_output_ND.shape[1]
    out = routed_output_ND.new_empty(t, d)
    layout = _forward_layout(t * k, d, k)
    grid = (triton.cdiv(t, layout["BLOCK_T"]) * triton.cdiv(d, layout["BLOCK_D"]),)
    _forward_kernel[grid](
        routed_output_ND,
        topk_scores_TK,
        row_of_route_N,
        out,
        t,
        D=d,
        K=k,
        **layout,
        **_OPTIONS,
    )
    return out


def backward(grad_TD, routed_output_ND, topk_scores_TK, row_of_route_N):
    """``(grad_routed_output_ND, grad_topk_scores_TK)`` for a contiguous
    ``grad_TD``."""
    n, d = routed_output_ND.shape
    k = topk_scores_TK.shape[1]
    grad_routed = torch.empty_like(routed_output_ND)
    grad_scores = torch.empty_like(topk_scores_TK)
    config = row_sum_order.config(row_sum_order.MIN_ROWS, d, element_size=4)
    routes, warps = _BACKWARD_LAYOUT[config.lanes]
    _backward_kernel[(triton.cdiv(n, routes),)](
        grad_TD,
        routed_output_ND,
        topk_scores_TK,
        row_of_route_N,
        grad_routed,
        grad_scores,
        n,
        D=d,
        K=k,
        ROUTES=routes,
        LANES=config.lanes,
        WARPS=config.warps,
        num_warps=warps,
        **_OPTIONS,
    )
    return grad_routed, grad_scores
