# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``moe_router_topk``, bitwise with native.

Native adds the bias, then runs ATen's radix-select ``topk`` with one block
per token. This kernel reads each score once and keeps the rows in one
warp's registers: a row spans L lanes (32 from 256 experts, at least K
below), each lane holding 4 contiguous scores of every 4 * L. It picks the
K largest, one pick per round, then puts the K ids in native's column order.

It orders values as ATen's CUDA topk does: by the float's bits mapped to a
key that orders like the floats, with -0 below +0, NaN above everything and
only equal bits tying. A pick is the largest key, then its first index (two
plain reductions), so ties go to the smaller index, as ``topk(sorted=False)``'s
do on CUDA.

Picks over slots (from 256 experts, and at 128 with K > 4 on many tokens):
each lane first takes its own two, three or four largest scores per group of
its scores, first index on ties, and the row's largest score left out, a few
passes over its registers. The K rounds then pick among those slots only (a
lane whose slot is picked moves the next one up), not over the whole row.
That is exact unless a score left out could be picked: if the largest one
is not below the K-th pick's key, the program redoes the K rounds over its
whole rows (a few percent of programs on router scores; most on rows with
many equal scores). Either way the picks, and so the bits, are the same.

Column order: the last pick's key is the K-th. Ids above it go first in
ascending id, then those equal to it in ascending id
(``topk(sorted=False)``'s column order on CUDA); lane r of a row holds pick
r and its column is its rank among the K by (above or tied, id), no scan
over the experts (a [rows, K] tile when K > L).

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

# Scores per lane load: 16 bytes.
_VEC = 4
# Few tokens (tuned on GB300 at the models' dims): below 256 experts, rows
# across up to 32 lanes up to _WIDE_TOKENS tokens; from 256, up to
# _ROW_TOKENS tokens, from _ROW_MIN_TOKENS or at E * K >= _ROW_PICKS: slots
# four deep at _DEEP_MIN_K <= K <= _DEEP_MAX_K, else rounds over the whole
# rows; and slots four deep up to _DEEP_PICKS_TOKENS tokens at E * K >=
# _ROW_PICKS and such K.
_WIDE_TOKENS = 2048
_ROW_TOKENS = 1024
_ROW_MIN_TOKENS = 192
_ROW_PICKS = 4096
_DEEP_MIN_K = 8
_DEEP_MAX_K = 16
_DEEP_PICKS_TOKENS = 8192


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
    key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return tl.where(x != x, 0x7FFFFFFF, key)


# Dims: G groups x C chunks of a lane's scores, BT rows, L lanes, V scores
# per lane load. A score's expert is (g * C + c) * L * V + l * V + v.


@triton.jit
def _lane_max(x):
    # [G, C, BT, L, V] -> [G, BT, L]: over each lane's registers.
    return tl.max(tl.max(x, axis=4), axis=1)


@triton.jit
def _lane_min(x):
    return tl.min(tl.min(x, axis=4), axis=1)


@triton.jit
def _row_max(x):
    # [G, BT, L] -> [BT]
    return tl.max(tl.max(x, axis=0), axis=1)


@triton.jit
def _row_min(x):
    return tl.min(tl.min(x, axis=0), axis=1)


@triton.jit
def _kernel(
    SCORES,
    BIAS,
    OUT,
    T,
    HAS_BIAS: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    L: tl.constexpr,
    V: tl.constexpr,
    BLOCK_T: tl.constexpr,
    DEPTH: tl.constexpr,
):
    EP: tl.constexpr = G * C * L * V
    NONE: tl.constexpr = 0x7FFFFFFF  # above every index
    # Padding, and each pick, below every float's key.
    LOWEST: tl.constexpr = -(2**31)
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    g = tl.arange(0, G)
    c = tl.arange(0, C)
    lane = tl.arange(0, L)
    v = tl.arange(0, V)
    e5 = (
        (g[:, None, None, None, None] * C + c[None, :, None, None, None]) * (L * V)
        + lane[None, None, None, :, None] * V
        + v[None, None, None, None, :]
    )
    t5 = t[None, None, :, None, None]
    if EP == E:
        mask = t5 < T
    else:
        mask = (t5 < T) & (e5 < E)
    s = tl.load(SCORES + t5 * E + e5, mask=mask, eviction_policy="evict_first")
    if HAS_BIAS:
        # Over [G, C, BT, L, V], so the bias takes the scores' layout.
        bias_ptr = BIAS + e5 + 0 * t5
        if EP == E:
            s = s + tl.load(bias_ptr)
        else:
            s = s + tl.load(bias_ptr, mask=(e5 < E) & (t5 >= 0))
    if EP == E:
        work = _key(s)
    else:
        work = tl.where(e5 < E, _key(s), LOWEST)
    index = tl.broadcast_to(e5, work.shape)
    # Lane r of a row holds pick r's id and key (a [BT, KP] tile if K > L).
    if K <= L:
        PK: tl.constexpr = L
        col = tl.broadcast_to(lane[None, :], [BLOCK_T, L])
    else:
        PK: tl.constexpr = KP
        col = tl.broadcast_to(tl.arange(0, KP)[None, :], [BLOCK_T, KP])
    ids = tl.zeros([BLOCK_T, PK], tl.int32)
    keys = tl.zeros([BLOCK_T, PK], tl.int32)
    best_key = tl.zeros([BLOCK_T], tl.int32)
    redo = 1
    if DEPTH > 0:
        # Each lane's DEPTH (2 or 3) largest per group, first index on ties,
        # and the largest next one of the row.
        m1 = _lane_max(work)
        i1 = _lane_min(tl.where(work == m1[:, None, :, :, None], index, NONE))
        rest = tl.where(index == i1[:, None, :, :, None], LOWEST, work)
        m2 = _lane_max(rest)
        i2 = _lane_min(tl.where(rest == m2[:, None, :, :, None], index, NONE))
        rest = tl.where(index == i2[:, None, :, :, None], LOWEST, rest)
        if DEPTH >= 3:
            m3 = _lane_max(rest)
            i3 = _lane_min(tl.where(rest == m3[:, None, :, :, None], index, NONE))
            rest = tl.where(index == i3[:, None, :, :, None], LOWEST, rest)
        if DEPTH == 4:
            m4 = _lane_max(rest)
            i4 = _lane_min(tl.where(rest == m4[:, None, :, :, None], index, NONE))
            rest = tl.where(index == i4[:, None, :, :, None], LOWEST, rest)
        m_next = _row_max(_lane_max(rest))
        for r in tl.static_range(K):
            # A slot's m1 is its largest; a tie with its m2 has the smaller
            # index in m1.
            best_key = _row_max(m1)
            best = _row_min(tl.where(m1 == best_key[None, :, None], i1, NONE))
            picked = i1 == best[None, :, None]
            m1 = tl.where(picked, m2, m1)
            i1 = tl.where(picked, i2, i1)
            if DEPTH == 4:
                m2 = tl.where(picked, m3, m2)
                i2 = tl.where(picked, i3, i2)
                m3 = tl.where(picked, m4, m3)
                i3 = tl.where(picked, i4, i3)
                m4 = tl.where(picked, LOWEST, m4)
            elif DEPTH == 3:
                m2 = tl.where(picked, m3, m2)
                i2 = tl.where(picked, i3, i2)
                m3 = tl.where(picked, LOWEST, m3)
            else:
                m2 = tl.where(picked, LOWEST, m2)
            ids = tl.where(col == r, best[:, None], ids)
            keys = tl.where(col == r, best_key[:, None], keys)
        # Exact unless a score left out of the slots could be among the picks.
        redo = tl.max(((m_next >= best_key) & (t < T)).to(tl.int32), axis=0)
    if redo > 0:
        for r in tl.static_range(K):
            # The largest key, then its first index: two plain reductions.
            best_key = _row_max(_lane_max(work))
            hit = work == best_key[None, None, :, None, None]
            best = _row_min(_lane_min(tl.where(hit, index, NONE)))
            work = tl.where(index == best[None, None, :, None, None], LOWEST, work)
            ids = tl.where(col == r, best[:, None], ids)
            keys = tl.where(col == r, best_key[:, None], keys)
    # The last pick's key is the K-th. Column order: the ids above it
    # ascending, then those equal to it ascending; each pick's column is its
    # rank by (above or tied, id).
    order = tl.where(keys > best_key[:, None], 0, EP) + ids
    order = tl.where(col < K, order, 2 * EP)
    if K <= L:
        column = tl.zeros([BLOCK_T, L], tl.int32)
        for q in tl.static_range(K):
            order_q = tl.sum(tl.where(col == q, order, 0), axis=1)
            column += (order_q[:, None] < order).to(tl.int32)
    else:
        column = tl.sum((order[:, None, :] < order[:, :, None]).to(tl.int32), axis=2)
    tl.store(
        OUT + t[:, None] * K + column,
        ids.to(tl.int64),
        mask=(t < T)[:, None] & (col < K),
    )


def _config(num_experts: int, top_k: int, num_tokens: int) -> tuple[int, int, int, int]:
    """(lanes per row, groups per lane, rows per lane, slot depth or 0 for
    picks over the whole rows), tuned on GB300 at the models' dims."""
    ep = max(_VEC, triton.next_power_of_2(num_experts))
    if ep < 256 and num_tokens <= _WIDE_TOKENS:
        # Few rows: a row across E / 4 lanes (up to 32, one row a warp), so
        # each round goes over 4 scores a lane; packing more rows into a warp
        # (fewer lanes each) only pays with many rows.
        return min(32, ep // _VEC), 1, 1, 0
    picks = num_experts * top_k
    # Each lane's top four of its scores per row: a program waits for its
    # slowest row, and with two slots K = 10 of 512 sends a row to its
    # whole-row rounds one time in ten (with four, about one in 4000: a lane
    # holding 5 of the 10 picks). Below K = 8 the four passes that fill the
    # slots cost about what they save; well above 16, most rows redo.
    deep = _DEEP_MIN_K <= top_k <= _DEEP_MAX_K
    if (
        ep >= 256
        and num_tokens <= _ROW_TOKENS
        and (picks >= _ROW_PICKS or num_tokens >= _ROW_MIN_TOKENS)
    ):
        return 32, 1, 1, 4 if deep else 0
    if ep >= 256 and deep and picks >= _ROW_PICKS and num_tokens <= _DEEP_PICKS_TOKENS:
        return 32, 1, 1, 4
    if ep >= 256:
        # Slots: each lane's top two of its 8 scores per row, two rows a lane
        # at 256 from 32k tokens.
        return 32, 1, 2 if ep == 256 and num_tokens >= 32768 else 1, 2
    # Fewer lanes per row, so more rows per warp, but at least K.
    lanes = min(ep // _VEC, max(4, triton.next_power_of_2(top_k)))
    if ep == 128 and top_k > 4 and num_tokens >= 32768:
        return lanes, 2, 1, 3
    return lanes, 1, 2 if ep == 32 else 1, 0


def moe_router_topk(
    scores_TE: torch.Tensor, expert_bias_E: torch.Tensor | None, top_k: int
) -> torch.Tensor:
    """The expert ids ``[T, K]`` int64, for inputs ``covers`` takes."""
    num_tokens, num_experts = scores_TE.shape
    out_TK = torch.empty(num_tokens, top_k, dtype=torch.int64, device=scores_TE.device)
    if num_tokens == 0:
        return out_TK
    lanes, groups, rows, depth = _config(num_experts, top_k, num_tokens)
    ep = max(_VEC, triton.next_power_of_2(num_experts))
    chunks = ep // (lanes * _VEC)
    # One warp; rows across lanes when a row takes fewer than 32.
    block_t = 32 // lanes * rows
    _kernel[(triton.cdiv(num_tokens, block_t),)](
        scores_TE,
        scores_TE if expert_bias_E is None else expert_bias_E,
        out_TK,
        num_tokens,
        HAS_BIAS=expert_bias_E is not None,
        E=num_experts,
        K=top_k,
        KP=triton.next_power_of_2(top_k),
        G=groups,
        C=chunks // groups,
        L=lanes,
        V=_VEC,
        BLOCK_T=block_t,
        DEPTH=depth,
        num_warps=1,
        **_OPTIONS,
    )
    return out_TK
