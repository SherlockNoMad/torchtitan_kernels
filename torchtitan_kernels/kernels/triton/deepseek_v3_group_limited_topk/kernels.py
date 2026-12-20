# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``deepseek_v3_group_limited_topk``, bitwise with native.

Native runs the bias add, ``topk(2)`` per group, the pairs' sum, ``topk`` over
the groups, a scatter into the group mask, ``masked_fill`` and the final
``topk``: one ATen kernel each, through T x E intermediates. This kernel does
it in one pass from one read of the scores, two tokens per program, one warp
each.

Every choice orders values as ATen's CUDA topk does: by the float's bits
mapped to a key that orders like the floats, with -0 below +0, NaN above
everything and only equal bits tying. Each pick is the largest key, then its
first index (two plain reductions), so ties go to the smaller index, as
``topk(sorted=False)``'s do on CUDA:

- ``s = scores + bias`` (one fp32 add, as native's);
- per group, the largest ``s`` and, without one element of it, the next
  (the same value if it occurs twice): the values ``topk(2)`` returns,
  recovered exactly from their keys (NaN as some NaN, which sums to NaN
  all the same); their sum is the group's score, from +0.0
  as ATen's sum starts (``(0 + v1) + v2``: two -0.0 sum to +0.0, and the
  order of the adds doesn't matter otherwise);
- the L best groups, by L picks; the others' experts become -inf;
- the K largest, by K picks. The last pick's key is the K-th: ids above it
  go first in ascending id, then those equal to it in ascending id
  (``topk(sorted=False)``'s column order on CUDA); each pick's column is its
  rank among the K by (above or tied, id), no scan over the experts.

No arithmetic beyond the two adds (``enable_fp_fusion=False``,
``enable_reflect_ftz=False`` anyway). Indexing is int64.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

MAX_EXPERTS = 1024
MAX_GROUP_SIZE = 256
MAX_TOP_K = 64
# The kernel unrolls its loop over the L picked groups: at L = 512 its first
# compile takes about 2 minutes. Models pick 3 or 4.
MAX_LIMITED_GROUPS = 64

# Tokens per program and warps (tuned on GB300).
_BLOCK_T = 2
_NUM_WARPS = 1


def covers(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> bool:
    """Whether the kernel takes these inputs: contiguous CUDA fp32 scores
    ``[T, E]`` with E <= 1024, a contiguous fp32 bias ``[E]`` on the same
    device or None, G dividing E into groups of 2 to 256, 1 <= L <= min(G, 64)
    and 1 <= K <= min(64, L * E / G)."""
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
    if num_expert_groups < 1 or num_experts % num_expert_groups:
        return False
    group_size = num_experts // num_expert_groups
    return (
        2 <= group_size <= MAX_GROUP_SIZE
        and 1 <= num_limited_groups <= min(num_expert_groups, MAX_LIMITED_GROUPS)
        and 1 <= top_k <= min(MAX_TOP_K, num_limited_groups * group_size)
    )


@triton.jit
def _key(x):
    """An int32 that orders like fp32 ``x`` as ATen's topk does: -0 below +0,
    NaN above everything, equal only for equal bits. -inf's key is
    -2^31 + 2^23 - 1; no float's is below it."""
    bits = x.to(tl.int32, bitcast=True)
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    return tl.where(x == x, key, 0x7FFFFFFF)


@triton.jit
def _value(key):
    """The fp32 of a key: exact, except that NaN's payload is lost."""
    return tl.where(key >= 0, key, key ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)


@TritonLauncher
@triton.jit
def _kernel(
    SCORES,
    BIAS,
    OUT,
    T,
    HAS_BIAS: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    P: tl.constexpr,
    PP: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    g = tl.arange(0, GP)
    p = tl.arange(0, PP)
    # Expert e = g * P + p, laid out [BLOCK_T, GP, PP], padding masked.
    e = g[:, None] * P + p[None, :]
    valid = (g < G)[:, None] & (p < P)[None, :]
    tmask = t < T
    mask = tmask[:, None, None] & valid[None, :, :]
    s = tl.load(SCORES + t[:, None, None] * (G * P) + e[None, :, :], mask=mask)
    if HAS_BIAS:
        s = s + tl.load(BIAS + e, mask=valid)[None, :, :]
    # Padding, and each pick, below every float's key.
    lowest = -(2**31)
    key = tl.where(mask, _key(s), lowest)
    # Each group's two largest values (topk(2)): the largest key, and the
    # next without one element of it (the same key if it occurs twice).
    k1 = tl.max(key, axis=2)
    n1 = tl.sum((key == k1[:, :, None]).to(tl.int32), axis=2)
    k2 = tl.max(tl.where(key == k1[:, :, None], lowest, key), axis=2)
    k2 = tl.where(n1 > 1, k1, k2)
    # ATen's sum starts from +0.0: (0 + v1) + v2, so two -0.0 sum to +0.0.
    group_score = (0.0 + _value(k1)) + _value(k2)
    group_work = tl.where((g < G)[None, :], _key(group_score), lowest)
    # The L best groups: the largest key, then its first index.
    for _ in tl.static_range(L):
        best_key = tl.max(group_work, axis=1)
        best = tl.min(tl.where(group_work == best_key[:, None], g, GP), axis=1)
        group_work = tl.where(g[None, :] == best[:, None], lowest, group_work)
    kept = (group_work == lowest) & (g < G)[None, :]
    # The other groups' experts are -inf.
    neg_inf_key = -(2**31) + 2**23 - 1
    key = tl.where(mask & ~kept[:, :, None], neg_inf_key, key)
    work = tl.reshape(key, [BLOCK_T, GP * PP])
    # The K largest, ties to the smaller index, as positions in the layout
    # (which order like the expert ids).
    col = tl.broadcast_to(tl.arange(0, GP * PP)[None, :], [BLOCK_T, GP * PP])
    k = tl.arange(0, KP)
    picks = tl.zeros([BLOCK_T, KP], tl.int32)
    keys = tl.zeros([BLOCK_T, KP], tl.int32)
    for r in tl.static_range(K):
        best_key = tl.max(work, axis=1)
        best = tl.min(tl.where(work == best_key[:, None], col, GP * PP), axis=1)
        work = tl.where(col == best[:, None], lowest, work)
        picks = tl.where(k[None, :] == r, best[:, None], picks)
        keys = tl.where(k[None, :] == r, best_key[:, None], keys)
    # The last pick's key is the K-th. Column order: the ids above it
    # ascending, then those equal to it ascending; each pick's column is its
    # rank by (above or tied, id).
    order = tl.where(keys > best_key[:, None], 0, GP * PP) + picks
    order = tl.where(k[None, :] < K, order, 2 * GP * PP)
    column = tl.sum((order[:, None, :] < order[:, :, None]).to(tl.int32), axis=2)
    ids = (picks // PP) * P + picks % PP
    out_mask = tmask[:, None] & (k[None, :] < K)
    tl.store(OUT + t[:, None] * K + column, ids.to(tl.int64), mask=out_mask)


def group_limited_topk(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> torch.Tensor:
    """The expert ids ``[T, K]`` int64."""
    num_tokens, num_experts = scores_TE.shape
    out_TK = torch.empty(num_tokens, top_k, dtype=torch.int64, device=scores_TE.device)
    if num_tokens == 0:
        return out_TK
    group_size = num_experts // num_expert_groups
    _kernel[(cdiv(num_tokens, _BLOCK_T),)](
        scores_TE,
        scores_TE if expert_bias_E is None else expert_bias_E,
        out_TK,
        num_tokens,
        HAS_BIAS=expert_bias_E is not None,
        G=num_expert_groups,
        GP=next_power_of_2(num_expert_groups),
        P=group_size,
        PP=next_power_of_2(group_size),
        L=num_limited_groups,
        K=top_k,
        KP=next_power_of_2(top_k),
        BLOCK_T=_BLOCK_T,
        num_warps=_NUM_WARPS,
        **_OPTIONS,
    )
    return out_TK
