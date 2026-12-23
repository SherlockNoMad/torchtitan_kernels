# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for the key gather of ``sparse_indexer_topk_scores`` and its
backward, bitwise with native's ``F.embedding``.

- ``_gather_kernel`` (forward): for each slot (t, k), the row native gathers
  (``gather[t, k]`` if ``topk[t, k] >= 0``, else ``t % S``), the slot's
  validity, and the gathered key row ``idx_k[row]``.
- ``_segment_sum_kernel`` (backward): ``grad_idx_k[s]``, the sum of the slot
  gradients of every slot that gathered row s, in the order of ATen's
  ``embedding_dense_backward`` (``EmbeddingBackwardKernel.cu``, two-pass
  path): ATen sorts the slots by row, stably (each row's slots in flat
  ``t * K + k`` order), sums each run of 10 consecutive slots of a row in
  float32 from +0.0 (``compute_grad_weight``), then the row's run sums in
  order from +0.0 (``sum_and_scatter``), and rounds once. A row no slot
  gathered is +0.0.
- ``_segment_sum_det_kernel`` (backward under deterministic algorithms):
  ATen's deterministic path instead. Each run's sum, and the sums of a
  row's runs, are float-float pairs (``two_sum``; ``det_add``): a row of
  at most 32 runs adds them in order, a longer one in 32 lanes (lane j adds
  runs j, j + 32, ..) folded by a halving tree; the pair rounds to bf16 once
  (``det_round``: hi rounded to odd toward lo, then to nearest).

The slots' order comes from ``torch.sort(stable=True)``: every stable sort of
the rows gives ATen's order. Each program sums one row's slots, several runs
at a time: their loads are independent, and their sums add to the row's in
ATen's order.

ATen takes two other paths without deterministic algorithms, which these
kernels don't model:
- at most 3072 slots: ``embedding_backward_feature_kernel`` (bf16
  accumulation per 32 slots). ``covers`` rejects these.
- a pool under 4 rows per SM (608 on GB300) with more than 30 slots per
  row: ``compute_grad_weight_atomic_accumulate`` adds the run sums with
  float32 atomics, so native isn't deterministic there. These kernels give
  ATen's two-pass result.

Copies, integer work and float32 adds only (``enable_fp_fusion=False``,
``enable_reflect_ftz=False``). Indexing is int64.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}

# ATen's embedding_dense_backward: slots per run (NROWS_PER_THREAD), and the
# most slots it sums with its feature kernel instead of sorting.
_RUN = 10
MAX_FEATURE_KERNEL_SLOTS = 3072
MAX_HEAD_DIM = 256

# Launch shapes (tuned on GB300): the gather takes 32 slots per program, in
# one warp (4x the bytes in flight per thread), or in 4 warps up to
# _GATHER_FEW_SLOTS slots, where those are faster (one warp pays from about
# 32k slots: 16 Kimi K3.1 tokens); the segment sum one row per program, 8
# runs at a time, 3 steps in flight.
_GATHER_SLOTS = 32
_GATHER_WARPS = 1
_GATHER_FEW_SLOTS = 16384
_GATHER_FEW_WARPS = 4
_RUNS = 8
_SEGMENT_WARPS = 2
_SEGMENT_STAGES = 3
# ATen's DET_LANES, which is also DET_MAX_SERIAL_PARTIALS; launch shape of
# the deterministic segment sum.
_LANES = 32
_DET_WARPS = 8
_DET_STAGES = 2


@triton.jit
def _gather_kernel(
    IDX_K,
    TOPK,
    GATHER,
    SELECTED,
    VALID,
    ROWS,
    num_entries,
    num_slots,
    num_pool_rows,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """BLOCK slots per program: the row each gathers, its validity and the
    gathered key row."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < num_entries
    topk = tl.load(TOPK + i, mask=mask, other=0)
    gather = tl.load(GATHER + i, mask=mask, other=0)
    valid = topk >= 0
    row = tl.where(valid, gather.to(tl.int64), (i // num_slots) % num_pool_rows)
    tl.store(VALID + i, valid.to(tl.int8), mask=mask)
    tl.store(ROWS + i, row.to(tl.int32), mask=mask)
    d = tl.arange(0, D)
    x = tl.load(IDX_K + row[:, None] * D + d[None, :], mask=mask[:, None])
    tl.store(SELECTED + i[:, None] * D + d[None, :], x, mask=mask[:, None])


@triton.jit
def _add_runs(total, runs, RUNS: tl.constexpr):
    """``total`` plus each of the RUNS run sums ``runs [RUNS, D]``, in order."""
    D: tl.constexpr = runs.shape[1]
    a = tl.permute(runs, (1, 0))
    if RUNS == 2:
        r0, r1 = tl.split(a)
        return (total + r0) + r1
    elif RUNS == 4:
        a = tl.reshape(a, [D, 2, 2])  # run 2 p + q
        q0, q1 = tl.split(a)
        r0, r2 = tl.split(q0)
        r1, r3 = tl.split(q1)
        return (((total + r0) + r1) + r2) + r3
    else:
        a = tl.reshape(a, [D, 2, 2, 2])  # run 4 p + 2 q + u
        u0, u1 = tl.split(a)
        u0q0, u0q1 = tl.split(u0)
        u1q0, u1q1 = tl.split(u1)
        r0, r4 = tl.split(u0q0)
        r2, r6 = tl.split(u0q1)
        r1, r5 = tl.split(u1q0)
        r3, r7 = tl.split(u1q1)
        return (((((((total + r0) + r1) + r2) + r3) + r4) + r5) + r6) + r7


@triton.jit
def _segment_sum_kernel(
    GRAD,
    PERM,
    OFFSETS,
    OUT,
    D: tl.constexpr,
    RUN: tl.constexpr,
    RUNS: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Row s of the key gradient per program: its slots ``PERM[OFFSETS[s]:
    OFFSETS[s + 1]]`` summed in runs of RUN, as ATen's two passes do."""
    s = tl.program_id(0).to(tl.int64)
    start = tl.load(OFFSETS + s)
    end = tl.load(OFFSETS + s + 1)
    d = tl.arange(0, D)
    r = tl.arange(0, RUNS)
    total = tl.zeros([D], tl.float32)
    for c in tl.range(start, end, RUN * RUNS, num_stages=STAGES):
        # A slot past the row's end adds +0.0, and a run past it sums to
        # +0.0: run sums and the total start at +0.0, so they are never
        # -0.0, and adding +0.0 leaves them unchanged.
        runs = tl.zeros([RUNS, D], tl.float32)
        for j in tl.static_range(RUN):
            idx = c + r * RUN + j
            m = idx < end
            slot = tl.load(PERM + idx, mask=m, other=0)
            g = tl.load(
                GRAD + slot[:, None] * D + d[None, :], mask=m[:, None], other=0.0
            )
            runs += g.to(tl.float32)
        total = _add_runs(total, runs, RUNS)
    tl.store(OUT + s * D + d, total.to(OUT.dtype.element_ty))


# ATen's deterministic path (``EmbeddingBackwardKernel.cu``: ``FloatFloat``,
# ``two_sum``, ``det_add``, ``det_round``).


@triton.jit
def _isfinite(x):
    return tl.abs(x) < float("inf")


@triton.jit
def _two_sum(a, b):
    """ATen's two_sum: s = a + b and its error, 0 for a non-finite s."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, tl.where(_isfinite(s), e, 0.0)


@triton.jit
def _fast_two_sum(a, b):
    """ATen's fast_two_sum, for |a| >= |b|."""
    s = a + b
    e = b - (s - a)
    return s, tl.where(_isfinite(s), e, 0.0)


@triton.jit
def _ff_add_f(hi, lo, y):
    """ATen's det_add(FloatFloat, float)."""
    s_hi, s_lo = _two_sum(hi, y)
    return _fast_two_sum(s_hi, lo + s_lo)


@triton.jit
def _ff_add_ff(hi, lo, y_hi, y_lo):
    """ATen's det_add(FloatFloat, FloatFloat)."""
    s_hi, s_lo = _two_sum(hi, y_hi)
    t_hi, t_lo = _two_sum(lo, y_lo)
    v_hi, v_lo = _fast_two_sum(s_hi, s_lo + t_hi)
    return _fast_two_sum(v_hi, v_lo + t_lo)


@triton.jit
def _ff_round(hi, lo):
    """ATen's det_round to bf16: hi rounded to odd toward lo, then RN."""
    bits = hi.to(tl.int32, bitcast=True)
    even = (bits & 1) == 0
    # nextafter(hi, lo > 0 ? +inf : -inf); |bits| steps away from zero when
    # lo has hi's sign.
    up = (lo > 0) == (hi > 0)
    stepped = tl.where(
        hi == 0,
        tl.where(lo > 0, 1, -2147483647),  # 0x00000001 or 0x80000001
        tl.where(up, bits + 1, bits - 1),
    )
    f = tl.where((lo != 0) & even, stepped.to(tl.float32, bitcast=True), hi)
    return f.to(tl.bfloat16)


@triton.jit
def _run_ff(GRAD, PERM, first, end, d, D: tl.constexpr, RUN: tl.constexpr):
    """One run's float-float sum per row of ``first [L]``: slots first ..
    first + RUN - 1 below end."""
    hi = tl.zeros([first.shape[0], D], tl.float32)
    lo = tl.zeros([first.shape[0], D], tl.float32)
    for j in tl.static_range(RUN):
        idx = first + j
        m = idx < end
        slot = tl.load(PERM + idx, mask=m, other=0)
        g = tl.load(GRAD + slot[:, None] * D + d[None, :], mask=m[:, None], other=0.0)
        n_hi, n_lo = _ff_add_f(hi, lo, g.to(tl.float32))
        hi = tl.where(m[:, None], n_hi, hi)
        lo = tl.where(m[:, None], n_lo, lo)
    return hi, lo


@triton.jit
def _tree_step(hi, lo, N: tl.constexpr):
    """[2 N, D] lanes -> [N, D]: lane l plus lane l + N, one step of ATen's
    halving tree."""
    D: tl.constexpr = hi.shape[1]
    x_hi, y_hi = tl.split(tl.permute(tl.reshape(hi, [2, N, D]), (1, 2, 0)))
    x_lo, y_lo = tl.split(tl.permute(tl.reshape(lo, [2, N, D]), (1, 2, 0)))
    return _ff_add_ff(x_hi, x_lo, y_hi, y_lo)


@triton.jit
def _segment_sum_det_kernel(
    GRAD,
    PERM,
    OFFSETS,
    OUT,
    D: tl.constexpr,
    RUN: tl.constexpr,
    LANES: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Row s of the key gradient per program, as ATen's deterministic path
    sums it: float-float run sums, added in order for at most LANES runs,
    else in LANES (32) lanes and a halving tree; rounded once."""
    s = tl.program_id(0).to(tl.int64)
    start = tl.load(OFFSETS + s)
    end = tl.load(OFFSETS + s + 1)
    num_runs = (end - start + RUN - 1) // RUN
    d = tl.arange(0, D)
    lane = tl.arange(0, LANES)
    if num_runs <= LANES:
        # In order from +0.0 (a single run comes out as itself).
        hi = tl.zeros([1, D], tl.float32)
        lo = tl.zeros([1, D], tl.float32)
        one = tl.arange(0, 1)
        for p in tl.range(0, num_runs, num_stages=STAGES):
            r_hi, r_lo = _run_ff(GRAD, PERM, start + p * RUN + one, end, d, D, RUN)
            hi, lo = _ff_add_ff(hi, lo, r_hi, r_lo)
        tl.store(OUT + s * D + d[None, :], _ff_round(hi, lo))
    else:
        # Lane j sums runs j, j + LANES, ..., then a fixed tree.
        hi = tl.zeros([LANES, D], tl.float32)
        lo = tl.zeros([LANES, D], tl.float32)
        for c in tl.range(0, num_runs, LANES, num_stages=STAGES):
            p = c + lane
            r_hi, r_lo = _run_ff(GRAD, PERM, start + p * RUN, end, d, D, RUN)
            n_hi, n_lo = _ff_add_ff(hi, lo, r_hi, r_lo)
            live = (p < num_runs)[:, None]
            hi = tl.where(live, n_hi, hi)
            lo = tl.where(live, n_lo, lo)
        # Lane l adds lane l + n, n = 16, 8, .., 1.
        hi, lo = _tree_step(hi, lo, 16)
        hi, lo = _tree_step(hi, lo, 8)
        hi, lo = _tree_step(hi, lo, 4)
        hi, lo = _tree_step(hi, lo, 2)
        hi, lo = _tree_step(hi, lo, 1)
        tl.store(OUT + s * D + d[None, :], _ff_round(hi, lo))


def covers(idx_q, idx_k, idx_w, topk_indices, gather_indices_TK) -> bool:
    """Whether these kernels take the inputs: contiguous CUDA bf16 ``idx_q
    [T, H, D]``, ``idx_k [S, D]`` and ``idx_w [T, H]`` on one device,
    contiguous int32 ``topk_indices`` and ``gather_indices [T, K]``, S >= 1,
    D a power of 2 in [16, 256], and T * K > 3072 (ATen sorts the slots)."""
    if idx_q.dim() != 3 or idx_k.dim() != 2 or topk_indices.dim() != 2:
        return False
    num_tokens, num_heads, d = idx_q.shape
    num_slots = topk_indices.shape[1]
    tensors = (idx_q, idx_k, idx_w, topk_indices, gather_indices_TK)
    return (
        idx_k.shape[1] == d
        and idx_w.shape == (num_tokens, num_heads)
        and topk_indices.shape[0] == num_tokens
        and gather_indices_TK.shape == topk_indices.shape
        and idx_k.shape[0] >= 1
        and 16 <= d <= MAX_HEAD_DIM
        and d & (d - 1) == 0
        and num_tokens * num_slots > MAX_FEATURE_KERNEL_SLOTS
        and idx_q.dtype == idx_k.dtype == idx_w.dtype == torch.bfloat16
        and topk_indices.dtype == gather_indices_TK.dtype == torch.int32
        and all(x.is_cuda and x.device == idx_q.device for x in tensors)
        and all(x.is_contiguous() for x in tensors)
    )


def gather(idx_k_SD, topk_TK, gather_TK):
    """``(selected_TKD, valid_TK, rows_TK)``: the gathered key rows, the
    slots' validity and the row each slot gathers."""
    num_tokens, num_slots = topk_TK.shape
    num_pool_rows, d = idx_k_SD.shape
    num_entries = num_tokens * num_slots
    selected_TKD = idx_k_SD.new_empty(num_tokens, num_slots, d)
    valid_TK = torch.empty_like(topk_TK, dtype=torch.bool)
    rows_TK = torch.empty_like(gather_TK)
    _gather_kernel[(triton.cdiv(num_entries, _GATHER_SLOTS),)](
        idx_k_SD,
        topk_TK,
        gather_TK,
        selected_TKD,
        valid_TK.view(torch.int8),
        rows_TK,
        num_entries,
        num_slots,
        num_pool_rows,
        D=d,
        BLOCK=_GATHER_SLOTS,
        num_warps=(
            _GATHER_FEW_WARPS if num_entries <= _GATHER_FEW_SLOTS else _GATHER_WARPS
        ),
        **_OPTIONS,
    )
    return selected_TKD, valid_TK, rows_TK


def _sorted_slots(rows_N, num_pool_rows):
    """``(perm, offsets)``: the slots by row, stably, and where each row's
    slots start (``offsets[S]`` = N)."""
    if num_pool_rows <= 1 << 16:
        # 16-bit keys (rows shifted into int16's range, in order): half the
        # radix passes.
        keys_N = (rows_N - (1 << 15)).to(torch.int16)
    else:
        keys_N = rows_N
    sorted_keys_N, perm_N = torch.sort(keys_N, stable=True)
    bounds = torch.arange(num_pool_rows + 1, device=rows_N.device, dtype=torch.int32)
    if keys_N.dtype == torch.int16:
        # Row S - 1's slots end at N: S's key would wrap around.
        offsets = torch.searchsorted(
            sorted_keys_N, (bounds[:-1] - (1 << 15)).to(torch.int16)
        )
        offsets = torch.cat([offsets, offsets.new_full((1,), rows_N.numel())])
    else:
        offsets = torch.searchsorted(sorted_keys_N, bounds)
    return perm_N, offsets


def gather_backward(grad_TKD, rows_TK, num_pool_rows):
    """``idx_k_SD``'s gradient, ``[S, D]``, from the gathered rows'
    gradient."""
    d = grad_TKD.shape[-1]
    # ATen's copy: the einsum backward's gradient is [T, D, K] in memory.
    grad_ND = grad_TKD.contiguous().view(-1, d)
    perm_N, offsets = _sorted_slots(rows_TK.reshape(-1), num_pool_rows)
    grad_SD = grad_ND.new_empty(num_pool_rows, d)
    if torch.are_deterministic_algorithms_enabled():
        _segment_sum_det_kernel[(num_pool_rows,)](
            grad_ND,
            perm_N,
            offsets,
            grad_SD,
            D=d,
            RUN=_RUN,
            LANES=_LANES,
            STAGES=_DET_STAGES,
            num_warps=_DET_WARPS,
            **_OPTIONS,
        )
        return grad_SD
    _segment_sum_kernel[(num_pool_rows,)](
        grad_ND,
        perm_N,
        offsets,
        grad_SD,
        D=d,
        RUN=_RUN,
        RUNS=_RUNS,
        STAGES=_SEGMENT_STAGES,
        num_warps=_SEGMENT_WARPS,
        **_OPTIONS,
    )
    return grad_SD
