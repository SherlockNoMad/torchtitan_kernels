# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``moe_router_topk``, bitwise with native.

Native adds the bias, then runs ATen's radix-select ``topk`` with one block
per token. This kernel reads each score once and picks the K largest with K
picks over the row in registers (about 1024 scores per program, one warp
from 256 experts), then puts the K ids in native's column order by ranking
them among themselves.

It orders values as ATen's CUDA topk does: by the float's bits mapped to a
key that orders like the floats, with -0 below +0, NaN above everything and
only equal bits tying. Each pick is the largest key, then its first index
(two plain reductions), so ties go to the smaller index, as
``topk(sorted=False)``'s do on CUDA. The last pick's key is the K-th: ids
above it go first in ascending id, then those equal to it in ascending id
(``topk(sorted=False)``'s column order on CUDA); each pick's column is its
rank among the K by (above or tied, id), no scan over the experts.

The bias add is the only arithmetic, one fp32 add as native's
(``enable_fp_fusion=False``, ``enable_reflect_ftz=False`` anyway). Indexing
is int64.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

MAX_EXPERTS = 1024
MAX_TOP_K = 64

# About this many scores per program, and one warp per program from 256
# experts (tuned on GB300).
_SCORES_PER_PROGRAM = 1024
_MAX_BLOCK_T = 8


def covers(
    scores_TE: torch.Tensor, expert_bias_E: torch.Tensor | None, top_k: int
) -> bool:
    """Whether the kernel takes these inputs: contiguous CUDA fp32 scores
    ``[T, E]`` with E <= 1024, a contiguous fp32 bias ``[E]`` on the same
    device or None, and 1 <= K <= min(64, E)."""
    if not (
        scores_TE.is_cuda
        and scores_TE.dim() == 2
        and scores_TE.dtype == torch.float32
        and scores_TE.is_contiguous()
        and 1 <= scores_TE.shape[1] <= MAX_EXPERTS
    ):
        return False
    num_experts = scores_TE.shape[1]
    if expert_bias_E is not None and not (
        expert_bias_E.device == scores_TE.device
        and expert_bias_E.dtype == torch.float32
        and expert_bias_E.shape == (num_experts,)
        and expert_bias_E.is_contiguous()
    ):
        return False
    return 1 <= top_k <= min(MAX_TOP_K, num_experts)


@triton.jit
def _key(x):
    """An int32 that orders like fp32 ``x`` as ATen's topk does: -0 below +0,
    NaN above everything, equal only for equal bits. -inf's key is
    -2^31 + 2^23 - 1; no float's is below it."""
    bits = x.to(tl.int32, bitcast=True)
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    return tl.where(x == x, key, 0x7FFFFFFF)


@triton.jit
def _kernel(
    SCORES,
    BIAS,
    OUT,
    T,
    HAS_BIAS: tl.constexpr,
    E: tl.constexpr,
    EP: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    e = tl.arange(0, EP)
    tmask = t < T
    mask = tmask[:, None] & (e < E)[None, :]
    s = tl.load(
        SCORES + t[:, None] * E + e[None, :], mask=mask, eviction_policy="evict_first"
    )
    if HAS_BIAS:
        s = s + tl.load(BIAS + e, mask=e < E)[None, :]
    # Padding, and each pick, below every float's key.
    lowest = -(2**31)
    work = tl.where(mask, _key(s), lowest)
    index = tl.broadcast_to(e[None, :], [BLOCK_T, EP])
    k = tl.arange(0, KP)
    ids = tl.zeros([BLOCK_T, KP], tl.int32)
    keys = tl.zeros([BLOCK_T, KP], tl.int32)
    for r in tl.static_range(K):
        # The largest key, then its first index: two plain reductions.
        best_key = tl.max(work, axis=1)
        best = tl.min(tl.where(work == best_key[:, None], index, EP), axis=1)
        work = tl.where(index == best[:, None], lowest, work)
        ids = tl.where(k[None, :] == r, best[:, None], ids)
        keys = tl.where(k[None, :] == r, best_key[:, None], keys)
    # The last pick's key is the K-th. Column order: the ids above it
    # ascending, then those equal to it ascending; each pick's column is its
    # rank by (above or tied, id).
    order = tl.where(keys > best_key[:, None], 0, EP) + ids
    order = tl.where(k[None, :] < K, order, 2 * EP)
    column = tl.sum((order[:, None, :] < order[:, :, None]).to(tl.int32), axis=2)
    out_mask = tmask[:, None] & (k[None, :] < K)
    tl.store(OUT + t[:, None] * K + column, ids.to(tl.int64), mask=out_mask)


def moe_router_topk(
    scores_TE: torch.Tensor, expert_bias_E: torch.Tensor | None, top_k: int
) -> torch.Tensor:
    """The expert ids ``[T, K]`` int64, for inputs ``covers`` takes."""
    num_tokens, num_experts = scores_TE.shape
    out_TK = torch.empty(num_tokens, top_k, dtype=torch.int64, device=scores_TE.device)
    if num_tokens == 0:
        return out_TK
    ep = triton.next_power_of_2(num_experts)
    block_t = max(1, min(_MAX_BLOCK_T, _SCORES_PER_PROGRAM // ep))
    _kernel[(triton.cdiv(num_tokens, block_t),)](
        scores_TE,
        scores_TE if expert_bias_E is None else expert_bias_E,
        out_TK,
        num_tokens,
        HAS_BIAS=expert_bias_E is not None,
        E=num_experts,
        EP=ep,
        K=top_k,
        KP=triton.next_power_of_2(top_k),
        BLOCK_T=block_t,
        num_warps=2 if ep <= 128 else 1,
        **_OPTIONS,
    )
    return out_TK
