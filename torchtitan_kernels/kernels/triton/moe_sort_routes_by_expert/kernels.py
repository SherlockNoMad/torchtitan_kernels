# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``moe_sort_routes_by_expert``, bitwise with native.

Native sorts the T * K routes with ATen's stable argsort, gathers each sorted
row's token (``x_TD[perm // K]``), and scatters ``arange`` into the inverse
permutation. Its gather reads a token's row once per route, and its backward,
an accumulating ``index_put``, sorts the N row indices again before adding
each token's rows. These kernels:

- sort with the same ATen call (a stable sort has one result, so any would
  do; this one is native's own);
- invert the permutation (``row_of_route_N[perm[n]] = n``);
- copy token-major: each program reads its tokens' rows once and writes them
  to their K sorted rows (``row_of_route_N``), so ``x_TD`` is read once;
- backward, token-major: ``x_TD``'s gradient for token t adds its K rows of
  the output gradient, in ascending row order, from +0, rounding to the
  dtype after each add as ``index_put``'s kernel does (``static_cast(
  float(acc) + float(g))``); for D <= 32 ATen takes its small-stride kernel,
  which adds in float32 and rounds once, and so does this one. The rows come
  from ``row_of_route_N``; no second sort.

Copies and integer work only, plus the adds: no fp contraction applies
(``enable_fp_fusion=False``, ``enable_reflect_ftz=False`` anyway). Indexing
is int64.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

DTYPES = (torch.bfloat16, torch.float16, torch.float32)
SORT_DTYPES = (torch.uint8, torch.int16, torch.int32, torch.int64)
MAX_TOP_K = 64

# Launch shapes (tuned on GB300): columns, tokens and warps per program.
_COPY_BLOCK_D = 2048
_COPY_TOKENS = 1
_COPY_WARPS = 8
_GRAD_BLOCK_D = 1024
_GRAD_TOKENS = 1
_GRAD_WARPS = 4
_INVERT_BLOCK = 1024
_SMALL_STRIDE = 32  # ATen's index_put adds in float32 at D <= this


def covers(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    expert_ids_sort_dtype: torch.dtype,
) -> bool:
    """Whether the kernels take these inputs: CUDA ``x_TD`` ``[T, D]`` in
    bf16, fp16 or fp32 with D >= 2 and contiguous rows, int64 contiguous ids
    ``[T, K]`` (1 <= K <= 64) on the same device, and an integer sort dtype.
    At D = 1 ATen's gradient takes its stride-1 ``index_put`` kernel, which
    sums 32 or more repeats of a row across a warp."""
    return (
        x_TD.is_cuda
        and x_TD.dim() == 2
        and x_TD.dtype in DTYPES
        and x_TD.shape[1] >= 2
        and x_TD.stride(1) == 1
        and topk_expert_ids_TK.device == x_TD.device
        and topk_expert_ids_TK.dim() == 2
        and topk_expert_ids_TK.dtype == torch.int64
        and topk_expert_ids_TK.is_contiguous()
        and topk_expert_ids_TK.shape[0] == x_TD.shape[0]
        and 1 <= topk_expert_ids_TK.shape[1] <= MAX_TOP_K
        and expert_ids_sort_dtype in SORT_DTYPES
    )


@TritonLauncher
@triton.jit
def _invert_kernel(PERM, ROW, N, BLOCK: tl.constexpr):
    """``ROW[PERM[n]] = n``."""
    n = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = n < N
    route = tl.load(PERM + n, mask=mask, other=0)
    tl.store(ROW + route, n, mask=mask)


@TritonLauncher
@triton.jit
def _copy_kernel(
    X,
    ROW,
    OUT,
    T,
    D,
    stride_x,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """``OUT[ROW[t * K + k], d] = X[t, d]``: tokens read once, written K times."""
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    tmask = t < T
    mask = tmask[:, None] & (d < D)[None, :]
    x = tl.load(X + t[:, None] * stride_x + d[None, :], mask=mask)
    for k in tl.static_range(K):
        row = tl.load(ROW + t * K + k, mask=tmask, other=0)
        tl.store(OUT + row[:, None] * D + d[None, :], x, mask=mask)


@TritonLauncher
@triton.jit
def _grad_kernel(
    G,
    ROW,
    GX,
    T,
    D,
    K: tl.constexpr,
    KP: tl.constexpr,
    ROUND_EACH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """``GX[t] = sum of G[ROW[t * K + k]]`` over k, rows in ascending order,
    from +0, rounding to GX's dtype after each add if ``ROUND_EACH``, else
    adding in float32 and rounding once."""
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    tmask = t < T
    mask = tmask[:, None] & (d < D)[None, :]
    # The token's K rows, and each one's rank among them (rows are distinct).
    k = tl.arange(0, KP)
    kmask = tmask[:, None] & (k < K)[None, :]
    rows = tl.load(ROW + t[:, None] * K + k[None, :], mask=kmask, other=0)
    rows = tl.where(kmask, rows, 9223372036854775807)
    rank = tl.sum((rows[:, None, :] < rows[:, :, None]).to(tl.int32), axis=2)
    acc = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
    for s in tl.static_range(K):
        row = tl.sum(tl.where(rank == s, rows, 0), axis=1)
        g = tl.load(G + row[:, None] * D + d[None, :], mask=mask, other=0.0)
        acc = acc + g.to(tl.float32)
        if ROUND_EACH:
            acc = acc.to(GX.dtype.element_ty).to(tl.float32)
    tl.store(GX + t[:, None] * D + d[None, :], acc.to(GX.dtype.element_ty), mask=mask)


def forward(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    expert_ids_sort_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(routed_input_ND, row_of_route_N)``."""
    num_tokens, dim = x_TD.shape
    top_k = topk_expert_ids_TK.shape[1]
    n = num_tokens * top_k
    # ATen's stable sort, as native's: one result for any stable sort.
    perm_N = torch.argsort(
        topk_expert_ids_TK.view(-1).to(expert_ids_sort_dtype), stable=True
    )
    row_of_route_N = torch.empty_like(perm_N)
    routed_ND = torch.empty(n, dim, dtype=x_TD.dtype, device=x_TD.device)
    if n == 0:
        return routed_ND, row_of_route_N
    _invert_kernel[(cdiv(n, _INVERT_BLOCK),)](
        perm_N, row_of_route_N, n, BLOCK=_INVERT_BLOCK, num_warps=4, **_OPTIONS
    )
    if dim == 0:
        return routed_ND, row_of_route_N
    block_d = min(_COPY_BLOCK_D, next_power_of_2(dim))
    _copy_kernel[(cdiv(num_tokens, _COPY_TOKENS), cdiv(dim, block_d))](
        x_TD,
        row_of_route_N,
        routed_ND,
        num_tokens,
        dim,
        x_TD.stride(0),
        K=top_k,
        BLOCK_T=_COPY_TOKENS,
        BLOCK_D=block_d,
        num_warps=min(_COPY_WARPS, max(1, block_d // 256)),
        **_OPTIONS,
    )
    return routed_ND, row_of_route_N


def backward(
    grad_routed_ND: torch.Tensor, row_of_route_N: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """``x_TD``'s gradient, its ``num_tokens`` rows (contiguous, in the
    tangent's dtype, which is ``x_TD``'s)."""
    dim = grad_routed_ND.shape[1]
    top_k = row_of_route_N.numel() // max(num_tokens, 1)
    grad_x_TD = torch.empty(
        num_tokens, dim, dtype=grad_routed_ND.dtype, device=grad_routed_ND.device
    )
    if num_tokens == 0 or dim == 0:
        return grad_x_TD
    grad_routed_ND = grad_routed_ND.contiguous()
    block_d = min(_GRAD_BLOCK_D, next_power_of_2(dim))
    _grad_kernel[(cdiv(num_tokens, _GRAD_TOKENS), cdiv(dim, block_d))](
        grad_routed_ND,
        row_of_route_N,
        grad_x_TD,
        num_tokens,
        dim,
        K=top_k,
        KP=next_power_of_2(top_k),
        ROUND_EACH=dim > _SMALL_STRIDE,
        BLOCK_T=_GRAD_TOKENS,
        BLOCK_D=block_d,
        num_warps=min(_GRAD_WARPS, max(1, block_d // 256)),
        **_OPTIONS,
    )
    return grad_x_TD
