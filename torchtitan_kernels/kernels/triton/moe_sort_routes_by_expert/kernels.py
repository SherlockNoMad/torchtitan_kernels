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

- up to 8192 routes (RL decode and prefill chunks), the whole forward in one
  launch: a route's row is its rank by (expert id cast to the sort dtype,
  route), the number of routes before it in that order, which is where a
  stable sort puts it (a stable sort has one result); each program counts
  the ranks of its token's K routes over all N and copies the token's row
  to them;
- past that, with uint8 or int16 keys (up to 32768 experts), a stable
  counting sort over buckets of keys, one key per bucket for keys -1 to 2044
  (any uint8 key): per block of routes, its count per bucket and each route's
  count of the block's earlier routes in its bucket (from a sort of the
  block by (bucket, route)); per bucket, an exclusive prefix over blocks;
  then a route's row is its bucket's start plus those two counts
  (``row_of_route_N``). The rare routes with keys outside -1 to 2044 count
  their bucket's routes before them by (key, route) over all N: exact, but
  slow if many routes have such keys (more than 2045 experts);
- with wider keys, sort with the same ATen call as native and invert the
  permutation (``row_of_route_N[perm[n]] = n``);
- either way, then copy token-major: each program reads its tokens' rows once
  and writes them to their K sorted rows, so ``x_TD`` is read once;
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
# The one-launch forward (_fused_kernel) up to this many routes: its rank
# count grows as N^2, ATen's sort (more launches) about as N.
_FUSED_MAX_ROUTES = 8192
_FUSED_PROGRAMS = 152
_FUSED_MIN_BLOCK_D = 512
_FUSED_TILE_BYTES = 65536
_FUSED_BLOCK_N = 256
_FUSED_SMALL_BLOCK_N = 128  # up to 256 routes
_FUSED_RANK_TILE = 4096
_FUSED_WARPS = 8
_FUSED_D_PER_WARP = 64
_UNROLL_CHUNKS = tl.constexpr(8)  # chunks of the rank count unrolled
# The counting sort past _FUSED_MAX_ROUTES, for uint8 and int16 keys: buckets
# for int16 keys (keys -1 to _COUNT_BUCKETS - 4 get one each); routes per
# count block (a power of 2 giving about _COUNT_TARGET_BLOCKS blocks) and its
# warps; buckets per offsets program and blocks per step; routes per rank
# program, its warps, and its outer buckets' count step.
_COUNT_SORT_DTYPES = (torch.uint8, torch.int16)
_COUNT_BUCKETS = 2048
_COUNT_MIN_BLOCK = 256
_COUNT_MAX_BLOCK = 1024
_COUNT_TARGET_BLOCKS = 512
_COUNT_WARPS = 4
_COUNT_GROUP = 8
_COUNT_SCAN_BLOCKS = 512
_COUNT_RANK_BLOCK = 1024
_COUNT_RANK_WARPS = 4
_COUNT_OUTER_BLOCK_N = 32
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


@triton.jit
def _rank_key(ids, N_BITS: tl.constexpr, SORT_BITS: tl.constexpr):
    """Int64 ids as native's sort keys (``ids.to(sort dtype)``, wrapping as
    the cast does), widened and times 2^N_BITS: plus its route (< 2^N_BITS),
    a route's key orders like (key, route), as a stable sort does."""
    if SORT_BITS == 8:
        key = ids.to(tl.uint8).to(tl.int32)
    elif SORT_BITS == 16:
        key = ids.to(tl.int16).to(tl.int32)
    else:
        key = ids.to(tl.int32)
    if SORT_BITS + N_BITS > 31:
        key = key.to(tl.int64)
    return key << N_BITS


@triton.jit
def _routes_before(
    IDS,
    mine,
    m0,
    N,
    N_BITS: tl.constexpr,
    SORT_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``[routes, BLOCK_N]``, 1 where route ``m0 + j`` sorts before ``mine``'s."""
    m = m0 + tl.arange(0, BLOCK_N)
    in_range = m < N
    other = _rank_key(tl.load(IDS + m, mask=in_range, other=0), N_BITS, SORT_BITS)
    other = other + m.to(other.dtype)
    return ((other[None, :] < mine[:, None]) & in_range[None, :]).to(tl.int32)


@triton.jit
def _fused_kernel(
    X,
    IDS,
    ROW,
    OUT,
    D,
    stride_x,
    N,
    K: tl.constexpr,
    KP: tl.constexpr,
    N_BITS: tl.constexpr,
    SORT_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_PROGRAMS: tl.constexpr,
    D_STEPS: tl.constexpr,
):
    """The whole forward for few routes: token t's K rows are its routes'
    ranks by (key, route) among all N, the stable sort's positions
    (``ROW``); the token's row is copied to them, D_STEPS column blocks per
    program."""
    t = tl.program_id(0).to(tl.int64)
    pd = tl.program_id(1)
    # The first column block loads while the ranks are counted.
    d = pd.to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    x = tl.load(X + t * stride_x + d, mask=d < D)
    k = tl.arange(0, KP)
    k_mask = k < K
    route = t * K + k
    mine = _rank_key(tl.load(IDS + route, mask=k_mask, other=0), N_BITS, SORT_BITS)
    mine = mine + route.to(mine.dtype)
    # Counts per (route, lane), summed once at the end.
    count = tl.zeros([KP, BLOCK_N], tl.int32)
    if N_CHUNKS <= _UNROLL_CHUNKS:
        for c in tl.static_range(N_CHUNKS):
            count += _routes_before(
                IDS, mine, c * BLOCK_N, N, N_BITS, SORT_BITS, BLOCK_N
            )
    else:
        for m0 in tl.range(0, N, BLOCK_N):
            count += _routes_before(IDS, mine, m0, N, N_BITS, SORT_BITS, BLOCK_N)
    rows = tl.sum(count, axis=1).to(tl.int64)
    if pd == 0:
        tl.store(ROW + route, rows, mask=k_mask)
    for j in tl.static_range(D_STEPS):
        if j > 0:
            d = (pd + j * D_PROGRAMS).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
            x = tl.load(X + t * stride_x + d, mask=d < D)
        # The K copies as one [K, BLOCK_D] store.
        tl.store(
            OUT + rows[:, None] * D + d[None, :],
            tl.broadcast_to(x[None, :], [KP, BLOCK_D]),
            mask=k_mask[:, None] & (d < D)[None, :],
        )


@triton.jit
def _bucket(ids, SORT_BITS: tl.constexpr, NB: tl.constexpr):
    """The counting sort's bucket of int64 ids, by their sort key
    (``ids.to(sort dtype)``): the key itself for uint8 keys (NB = 256);
    for wider keys, bucket 0 for keys below -1, key + 2 for keys -1 to
    NB - 4, and NB - 1 above. Buckets order like keys; one key per bucket
    except the two outer ones."""
    if SORT_BITS == 8:
        return ids.to(tl.uint8).to(tl.int32)
    if SORT_BITS == 16:
        key = ids.to(tl.int16).to(tl.int32)
    else:
        key = ids.to(tl.int32)
    return tl.where(key < -1, 0, tl.where(key > NB - 4, NB - 1, key + 2))


@triton.jit
def _count_kernel(
    IDS,
    HIST,
    LOCAL,
    N,
    SORT_BITS: tl.constexpr,
    NB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Block b of BLOCK routes: its routes per bucket (``HIST[b]``), and each
    route's count of the block's earlier routes in its bucket (``LOCAL``):
    sorted by (bucket, route), the route at position p has p minus the
    block's routes in lower buckets before it."""
    b = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    in_range = b * BLOCK + i < N
    bucket = _bucket(
        tl.load(IDS + b * BLOCK + i, mask=in_range, other=0), SORT_BITS, NB
    )
    hist = tl.histogram(bucket, NB, mask=in_range)
    # Lanes past N take bucket NB, after every route.
    order = tl.sort(tl.where(in_range, bucket, NB) * BLOCK + i)
    order_bucket = order // BLOCK
    lower = tl.gather(
        tl.cumsum(hist, axis=0) - hist, tl.minimum(order_bucket, NB - 1), 0
    )
    tl.store(LOCAL + b * BLOCK + order % BLOCK, i - lower, mask=order_bucket < NB)
    tl.store(HIST + b * NB + tl.arange(0, NB), hist)


@triton.jit
def _offsets_kernel(
    HIST,
    OFF,
    BUCKET_BEFORE,
    GROUP_TOTAL,
    B,
    NB: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    """Buckets [j * GROUP, (j + 1) * GROUP): each one's routes in blocks
    before b (``OFF[b]``), its group's routes in buckets before it
    (``BUCKET_BEFORE``) and the group's total (``GROUP_TOTAL[j]``)."""
    j = tl.program_id(0)
    bucket = j * GROUP + tl.arange(0, GROUP)
    total = tl.zeros([GROUP], tl.int32)
    for b0 in tl.range(0, B, BLOCKS):
        b = b0 + tl.arange(0, BLOCKS)
        offs = b.to(tl.int64)[:, None] * NB + bucket[None, :]
        mask = (b < B)[:, None]
        h = tl.load(HIST + offs, mask=mask, other=0)
        tl.store(OFF + offs, total[None, :] + tl.cumsum(h, axis=0) - h, mask=mask)
        total += tl.sum(h, axis=0)
    tl.store(BUCKET_BEFORE + bucket, tl.cumsum(total, axis=0) - total)
    tl.store(GROUP_TOTAL + j, tl.sum(total, axis=0))


@triton.jit
def _rank_kernel(
    IDS,
    LOCAL,
    OFF,
    BUCKET_BEFORE,
    GROUP_TOTAL,
    ROW,
    N,
    SORT_BITS: tl.constexpr,
    NB: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``ROW``: each route's position in the stable sort, its bucket's start
    plus the bucket's routes in earlier count blocks and earlier in its own.
    Routes in the outer buckets (keys outside -1 to NB - 4, wider keys only)
    count the bucket's routes before them by (key, route) instead."""
    n = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = n < N
    ids = tl.load(IDS + n, mask=mask, other=0)
    bucket = _bucket(ids, SORT_BITS, NB)
    group_total = tl.load(GROUP_TOTAL + tl.arange(0, NB // GROUP))
    start = tl.gather(
        tl.cumsum(group_total, axis=0) - group_total, bucket // GROUP, 0
    ) + tl.load(BUCKET_BEFORE + bucket, mask=mask, other=0)
    rows = start + tl.load(OFF + (n // BLOCK_ROUTES) * NB + bucket, mask=mask, other=0)
    rows += tl.load(LOCAL + n, mask=mask, other=0)
    if SORT_BITS > 8:
        outer = ((bucket == 0) | (bucket == NB - 1)) & mask
        if tl.max(outer.to(tl.int32), axis=0) > 0:
            if SORT_BITS == 16:
                key = ids.to(tl.int16).to(tl.int32)
            else:
                key = ids.to(tl.int32)
            count = tl.zeros([BLOCK], tl.int32)
            for m0 in tl.range(0, N, BLOCK_N):
                m = m0 + tl.arange(0, BLOCK_N)
                other_ids = tl.load(IDS + m, mask=m < N, other=0)
                if SORT_BITS == 16:
                    other = other_ids.to(tl.int16).to(tl.int32)
                else:
                    other = other_ids.to(tl.int32)
                before = (other[None, :] < key[:, None]) | (
                    (other[None, :] == key[:, None]) & (m[None, :] < n[:, None])
                )
                same = _bucket(other_ids, SORT_BITS, NB)[None, :] == bucket[:, None]
                count += tl.sum((before & same & (m < N)[None, :]).to(tl.int32), axis=1)
            rows = tl.where(outer, start + count, rows)
    tl.store(ROW + n, rows.to(tl.int64), mask=mask)


@triton.jit
def _invert_kernel(PERM, ROW, N, BLOCK: tl.constexpr):
    """``ROW[PERM[n]] = n``."""
    n = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = n < N
    route = tl.load(PERM + n, mask=mask, other=0)
    tl.store(ROW + route, n, mask=mask)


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


def _copy(
    x_TD: torch.Tensor, row_of_route_N: torch.Tensor, routed_ND: torch.Tensor
) -> None:
    """``routed_ND[row_of_route_N[t * K + k]] = x_TD[t]``, token-major."""
    num_tokens, dim = x_TD.shape
    block_d = min(_COPY_BLOCK_D, triton.next_power_of_2(dim))
    _copy_kernel[(triton.cdiv(num_tokens, _COPY_TOKENS), triton.cdiv(dim, block_d))](
        x_TD,
        row_of_route_N,
        routed_ND,
        num_tokens,
        dim,
        x_TD.stride(0),
        K=row_of_route_N.numel() // num_tokens,
        BLOCK_T=_COPY_TOKENS,
        BLOCK_D=block_d,
        num_warps=min(_COPY_WARPS, max(1, block_d // 256)),
        **_OPTIONS,
    )


def _fused_forward(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    expert_ids_sort_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``forward`` in one launch, for 1 <= N <= _FUSED_MAX_ROUTES and a sort
    dtype of up to 32 bits."""
    num_tokens, dim = x_TD.shape
    top_k = topk_expert_ids_TK.shape[1]
    n = num_tokens * top_k
    kp = triton.next_power_of_2(top_k)
    row_of_route_N = torch.empty(n, dtype=torch.int64, device=x_TD.device)
    routed_ND = x_TD.new_empty(n, dim)
    # About _FUSED_PROGRAMS programs: column blocks of at least
    # _FUSED_MIN_BLOCK_D, a [K, BLOCK_D] tile of at most _FUSED_TILE_BYTES.
    d_programs = min(
        max(1, _FUSED_PROGRAMS // num_tokens), triton.cdiv(dim, _FUSED_MIN_BLOCK_D)
    )
    max_block_d = max(64, _FUSED_TILE_BYTES // (kp * x_TD.element_size()))
    block_d = min(max_block_d, triton.next_power_of_2(triton.cdiv(dim, d_programs)))
    d_blocks = triton.cdiv(dim, block_d)
    d_programs = min(d_programs, d_blocks)
    block_n = min(
        _FUSED_BLOCK_N if n > 2 * _FUSED_SMALL_BLOCK_N else _FUSED_SMALL_BLOCK_N,
        max(16, _FUSED_RANK_TILE // kp),
        triton.next_power_of_2(n),
    )
    _fused_kernel[(num_tokens, d_programs)](
        x_TD,
        topk_expert_ids_TK,
        row_of_route_N,
        routed_ND,
        dim,
        x_TD.stride(0),
        n,
        K=top_k,
        KP=kp,
        N_BITS=max(1, (n - 1).bit_length()),
        SORT_BITS=torch.iinfo(expert_ids_sort_dtype).bits,
        BLOCK_N=block_n,
        N_CHUNKS=triton.cdiv(n, block_n),
        BLOCK_D=block_d,
        D_PROGRAMS=d_programs,
        D_STEPS=triton.cdiv(d_blocks, d_programs),
        num_warps=max(1, min(_FUSED_WARPS, block_d // _FUSED_D_PER_WARP)),
        **_OPTIONS,
    )
    return routed_ND, row_of_route_N


def _counting_forward(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    expert_ids_sort_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``forward`` by a stable counting sort over buckets of sort keys, in
    three launches, for a sort dtype of up to 32 bits."""
    num_tokens, dim = x_TD.shape
    top_k = topk_expert_ids_TK.shape[1]
    n = num_tokens * top_k
    device = x_TD.device
    sort_bits = torch.iinfo(expert_ids_sort_dtype).bits
    nb = 256 if sort_bits == 8 else _COUNT_BUCKETS
    block = min(
        _COUNT_MAX_BLOCK,
        max(
            _COUNT_MIN_BLOCK,
            triton.next_power_of_2(triton.cdiv(n, _COUNT_TARGET_BLOCKS)),
        ),
    )
    num_blocks = triton.cdiv(n, block)
    hist = torch.empty(num_blocks, nb, dtype=torch.int32, device=device)
    local = torch.empty(n, dtype=torch.int32, device=device)
    _count_kernel[(num_blocks,)](
        topk_expert_ids_TK,
        hist,
        local,
        n,
        SORT_BITS=sort_bits,
        NB=nb,
        BLOCK=block,
        num_warps=_COUNT_WARPS,
        **_OPTIONS,
    )
    off = torch.empty_like(hist)
    bucket_before = torch.empty(nb, dtype=torch.int32, device=device)
    group_total = torch.empty(nb // _COUNT_GROUP, dtype=torch.int32, device=device)
    _offsets_kernel[(nb // _COUNT_GROUP,)](
        hist,
        off,
        bucket_before,
        group_total,
        num_blocks,
        NB=nb,
        GROUP=_COUNT_GROUP,
        BLOCKS=min(_COUNT_SCAN_BLOCKS, triton.next_power_of_2(num_blocks)),
        num_warps=4,
        **_OPTIONS,
    )
    row_of_route_N = torch.empty(n, dtype=torch.int64, device=device)
    _rank_kernel[(triton.cdiv(n, _COUNT_RANK_BLOCK),)](
        topk_expert_ids_TK,
        local,
        off,
        bucket_before,
        group_total,
        row_of_route_N,
        n,
        SORT_BITS=sort_bits,
        NB=nb,
        GROUP=_COUNT_GROUP,
        BLOCK_ROUTES=block,
        BLOCK=_COUNT_RANK_BLOCK,
        BLOCK_N=_COUNT_OUTER_BLOCK_N,
        num_warps=_COUNT_RANK_WARPS,
        **_OPTIONS,
    )
    routed_ND = x_TD.new_empty(n, dim)
    if dim > 0:
        _copy(x_TD, row_of_route_N, routed_ND)
    return routed_ND, row_of_route_N


def forward(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    expert_ids_sort_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(routed_input_ND, row_of_route_N)``."""
    num_tokens, dim = x_TD.shape
    top_k = topk_expert_ids_TK.shape[1]
    n = num_tokens * top_k
    if 0 < n <= _FUSED_MAX_ROUTES and expert_ids_sort_dtype != torch.int64:
        return _fused_forward(x_TD, topk_expert_ids_TK, expert_ids_sort_dtype)
    if n > _FUSED_MAX_ROUTES and expert_ids_sort_dtype in _COUNT_SORT_DTYPES:
        return _counting_forward(x_TD, topk_expert_ids_TK, expert_ids_sort_dtype)
    # ATen's stable sort, as native's: one result for any stable sort.
    perm_N = torch.argsort(
        topk_expert_ids_TK.view(-1).to(expert_ids_sort_dtype), stable=True
    )
    row_of_route_N = torch.empty_like(perm_N)
    routed_ND = x_TD.new_empty(n, dim)
    if n == 0:
        return routed_ND, row_of_route_N
    _invert_kernel[(triton.cdiv(n, _INVERT_BLOCK),)](
        perm_N, row_of_route_N, n, BLOCK=_INVERT_BLOCK, num_warps=4, **_OPTIONS
    )
    if dim == 0:
        return routed_ND, row_of_route_N
    _copy(x_TD, row_of_route_N, routed_ND)
    return routed_ND, row_of_route_N


def backward(
    grad_routed_ND: torch.Tensor, row_of_route_N: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """``x_TD``'s gradient, its ``num_tokens`` rows (contiguous, in the
    tangent's dtype, which is ``x_TD``'s)."""
    dim = grad_routed_ND.shape[1]
    top_k = row_of_route_N.numel() // max(num_tokens, 1)
    grad_x_TD = grad_routed_ND.new_empty(num_tokens, dim)
    if num_tokens == 0 or dim == 0:
        return grad_x_TD
    grad_routed_ND = grad_routed_ND.contiguous()
    block_d = min(_GRAD_BLOCK_D, triton.next_power_of_2(dim))
    _grad_kernel[(triton.cdiv(num_tokens, _GRAD_TOKENS), triton.cdiv(dim, block_d))](
        grad_routed_ND,
        row_of_route_N,
        grad_x_TD,
        num_tokens,
        dim,
        K=top_k,
        KP=triton.next_power_of_2(top_k),
        ROUND_EACH=dim > _SMALL_STRIDE,
        BLOCK_T=_GRAD_TOKENS,
        BLOCK_D=block_d,
        num_warps=min(_GRAD_WARPS, max(1, block_d // 256)),
        **_OPTIONS,
    )
    return grad_x_TD
