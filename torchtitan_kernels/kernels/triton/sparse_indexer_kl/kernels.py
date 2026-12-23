# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``sparse_indexer_kl`` that match its native reference
bit for bit on the validated environment below.

Native (eager) masks the logits (-inf in invalid slots, 0 across a row with
no valid slot), runs log_softmax over each row of K slots (ATen's
SoftMax.cu), forms ``where(valid, xlogy(w, t) - w * log_q, 0)`` per slot and
sums it over every slot with ATen's sum. Its backward is the masked
elementwise gradient ``-g * w`` through log_softmax's backward. These
kernels reproduce its sums:

- Forward, a row's sum of ``exp(x - max)`` (K <= 2048): lane l of a warp
  adds slots l, l + 32, l + 64, ... in order; the 32 lanes combine by a
  butterfly (offsets 16, 8, .., 1), a halving tree.
  ``log_q = (x - max) - log(sum)``.
- Forward, the loss: the per-slot terms in the order of ATen's sum over all
  T * K slots, without writing them out: ``CTAS`` CTAs of BW threads in the
  order ``kernels/triton/full_sum_order.py`` states, chunk g holding slots
  [4 BW g, 4 BW (g + 1)); an atomic ticket picks the last CTA to finish, as
  in ATen. A chunk holds whole rows (4 BW is a multiple of K), so one
  program per CTA reads each row's max and log-sum once per chunk. Past 2^29 slots,
  native's sum splits for 32-bit indexing: the kernels write the terms and
  run native's sum on them. At K = 512 the CTA's program computes its own
  rows' max and log-sum first (``_fused_kernel``), one launch instead of
  two.
- Forward at RL token counts (K = 512 and 1024 up to 1024 tokens, K = 2048
  from 2 to 128), one kernel with one program per row
  (``_row_programs_kernel``): the row's stats and terms (4 warps; lane l's
  chain runs through the warps in turn, the same order), the terms stored
  to a scratch; the last of a CTA's row programs to finish adds the CTA's
  chunks' terms in order, and the last CTA the CTAs' sums. A single CTA of
  more than 4 chunks hands its sum to finisher programs (``_finish``), each
  adding every chunk at a slice of the CTA's threads.
- Forward at K = 2048, where a chunk is one row (up to 2^29 slots), other
  token counts: CTAs of up to 4 rows run one
  kernel (``_rows_kernel``), the 4 rows' stats with 2 warps per row, then
  their terms. Larger CTAs run two:
  ``_row_stats_2048_kernel``, one warp per row, which also writes the
  row's last valid slot, then the CTA sums: up to 8 rows per CTA
  ``_cta_rows_kernel``, one program per CTA adding its rows in order up to
  each row's last valid slot; more rows ``_block_sum_kernel``, which
  splits each CTA by slots into blocks of 512, one program per block,
  adding the CTA's rows in order and skipping a row with no valid slot in
  its block; the CTA's last block program runs the CTA's tree.
- Backward, the row sum ``S`` of log_softmax's output gradient: for
  K <= 1024 in the forward's lane order; for K = 2048, 256 lanes, lane t
  adds the elements of its 4-vectors t and t + 256 in order, then a halving
  tree within each warp and over the 8 warps. The gradient is
  ``fma(-exp(log_q), S, g_slot)`` on valid slots (native's multiply and
  subtraction contracted to one fma), 0 elsewhere.

Slots past a row's last valid slot add nothing to any of these sums (+0
terms and exps, or NaN onto a sum that is already NaN), so at K = 2048 the
kernels skip them (all but ``_row_programs_kernel``, which reads every
slot), and read the logits, t and w only where a 4-vector, a 16-iteration
tile or a 512-slot block has a valid slot.

A row's max doesn't change the bits: it is exact without NaNs, and a NaN
logit in a valid slot makes the row's sum, so every log-prob, NaN. A row
with no valid slot gets a NaN (or, at K = 2048, -inf) log-sum, which
nothing reads: all its terms and gradients are masked to 0.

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
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.full_sum_order import (
    combine,
    config,
    cta_sum,
    MAX_VALUES,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, tree
from torchtitan_kernels.kernels.triton.softmax_order import (
    add_vectors,
    lane_offsets,
    lane_sum,
)

# K values native's log_softmax runs in the orders above.
NUM_SLOTS = (512, 1024, 2048)

_NEG_INF = tl.constexpr(float("-inf"))
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _xlogy(x, y):
    """torch.special.xlogy: 0 where x == 0 (unless y is NaN)."""
    r = tl.where(x == 0, 0.0, x * libdevice.log(y))
    return tl.where(y != y, float("nan"), r)


@triton.jit
def _row_stats(LOGITS, VALID, MAX, LOG_SUM, rows, row_ok, one, K: tl.constexpr):
    """Rows ``rows`` (``[ROWS]``, one per warp of a ``ROWS``-warp program)
    where ``row_ok``: each row's max and log-sum, stored."""
    NUM_ITERS: tl.constexpr = K // 32
    # [NUM_ITERS, ROWS, 32]: lane l of row r's warp holds slots 32 i + l.
    lanes = (
        tl.arange(0, NUM_ITERS)[:, None, None] * 32
        + rows.to(tl.int64)[None, :, None] * K
        + tl.arange(0, 32)[None, None, :] * one
    )
    mask = row_ok[None, :, None]
    valid = tl.load(VALID + lanes, mask=mask, other=0) != 0
    x = tl.where(valid, tl.load(LOGITS + lanes, mask=mask, other=0.0), _NEG_INF)
    mx = tl.max(tl.max(x, axis=0), axis=1)
    e = libdevice.exp(x - mx[None, :, None])
    # Each lane's slots in order (a sequential in-thread cumsum), then a
    # butterfly over the 32 lanes.
    cumsum = tl.cumsum(e, axis=0)
    last = tl.arange(0, NUM_ITERS)[:, None, None] == NUM_ITERS - 1
    row_sum = tl.sum(tl.sum(tl.where(last, cumsum, 0.0), axis=0), axis=1)
    tl.store(MAX + rows, mx, mask=row_ok)
    tl.store(LOG_SUM + rows, libdevice.log(row_sum), mask=row_ok)


@triton.jit(do_not_specialize=["one"])
def _row_stats_kernel(
    LOGITS, VALID, MAX, LOG_SUM, TICKETS, T, one, K: tl.constexpr, ROWS: tl.constexpr
):
    """ROWS rows per program, one per warp: each row's max and log-sum. Also
    zeroes the CTA sum kernel's ticket counter, which runs next."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    _row_stats(LOGITS, VALID, MAX, LOG_SUM, rows, rows < T, one, K)
    if pid == 0:
        tl.store(TICKETS, 0)


@triton.jit
def _chunk_t(T_, g, N, K: tl.constexpr, R: tl.constexpr, MASKED: tl.constexpr):
    """Chunk g's ``t_TK``, [R, K]."""
    slots = g * (R * K) + tl.arange(0, R)[:, None] * K + tl.arange(0, K)[None, :]
    if MASKED:
        return tl.load(T_ + slots, mask=slots < N, other=0.0)
    else:
        return tl.load(T_ + slots)


@triton.jit
def _terms(
    LOGITS,
    VALID,
    t,
    W,
    MAX,
    LOG_SUM,
    g,
    N,
    K: tl.constexpr,
    R: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Chunk g's terms ``where(valid, xlogy(w, t) - w * log_q, 0)``, [R, K]
    for its R rows, given its ``t`` (``_chunk_t``); MASKED for the last
    chunk, which can end past slot N."""
    rr = tl.arange(0, R)
    slots = g * (R * K) + rr[:, None] * K + tl.arange(0, K)[None, :]
    rows = g * R + rr
    if MASKED:
        mask = slots < N
        row_ok = rows * K < N
        valid = tl.load(VALID + slots, mask=mask, other=0) != 0
        x = tl.load(LOGITS + slots, mask=mask, other=0.0)
        mx = tl.load(MAX + rows, mask=row_ok, other=0.0)
        log_sum = tl.load(LOG_SUM + rows, mask=row_ok, other=0.0)
        if MASS_WEIGHTED:
            w = tl.load(W + slots, mask=mask, other=0.0)
    else:
        valid = tl.load(VALID + slots) != 0
        x = tl.load(LOGITS + slots)
        mx = tl.load(MAX + rows)
        log_sum = tl.load(LOG_SUM + rows)
        if MASS_WEIGHTED:
            w = tl.load(W + slots)
    # Invalid slots' log_q is masked below.
    log_q = (x - mx[:, None]) - log_sum[:, None]
    if MASS_WEIGHTED:
        xlogy = _xlogy(w, t)
    else:
        # xlogy(t, t): a NaN t gives NaN through the product.
        w = t
        xlogy = tl.where(t == 0, 0.0, t * libdevice.log(t))
    return tl.where(valid, xlogy - w * log_q, 0.0)


@triton.jit
def _cta_sum_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    CTA_SUM,
    TICKETS,
    LOSS,
    N,
    CTAS,
    K: tl.constexpr,
    BW: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
):
    """One program per CTA of ATen's sum: its sum of the terms, in order;
    the last CTA to finish then adds the CTAs' sums, as ATen's does."""
    c = tl.program_id(0)
    R: tl.constexpr = 4 * BW // K
    acc = tl.zeros([R, K], tl.float32)
    num_full = N // (4 * BW)
    for g in tl.range(c, num_full, CTAS):
        t = _chunk_t(T_, g, N, K, R, False)
        acc += _terms(
            LOGITS, VALID, t, W, MAX, LOG_SUM, g, N, K, R, MASS_WEIGHTED, False
        )
    # A partial last chunk is its CTA's last.
    if (N % (4 * BW) != 0) & (num_full % CTAS == c):
        t = _chunk_t(T_, num_full, N, K, R, True)
        acc += _terms(
            LOGITS, VALID, t, W, MAX, LOG_SUM, num_full, N, K, R, MASS_WEIGHTED, True
        )
    _store_loss(acc, CTA_SUM, TICKETS, LOSS, c, CTAS, BW)


@triton.jit
def _store_loss(
    acc, CTA_SUM, TICKETS, LOSS, c, CTAS, BW: tl.constexpr, RESET: tl.constexpr = False
):
    """CTA c's sum of its ``[R, K]`` accumulators; the last CTA to finish
    then adds the CTAs' sums into LOSS, as ATen's does. RESET: that CTA
    also zeroes the ticket counter for the next launch."""
    # Thread t's accumulators are 4 t + e, e = 0..3.
    total = tl.reshape(cta_sum(acc, BW), [])
    if CTAS == 1:
        tl.store(LOSS, total)
    else:
        tl.store(CTA_SUM + c, total)
        tl.debug_barrier()
        # The ticket only picks which CTA adds; the order is by index: thread
        # t adds the sums of CTAs t, t + BW, .. in order, then a halving tree.
        # combine's order, written from +0 (one add more): with combine's
        # first load some variants compile to other code.
        if tl.atomic_add(TICKETS, 1, sem="acq_rel", scope="gpu") == CTAS - 1:
            if RESET:
                tl.store(TICKETS, 0)
            t = tl.arange(0, BW)
            v = tl.zeros([BW], tl.float32)
            for k in tl.range(0, CTAS, BW):
                v = v + tl.load(
                    CTA_SUM + k + t, mask=k + t < CTAS, other=0.0, cache_modifier=".cg"
                )
            tl.store(LOSS, tl.reshape(tree(tl.reshape(v, [1, BW]), 1, BW), []))


@triton.jit(do_not_specialize=["one"])
def _fused_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    CTA_SUM,
    TICKETS,
    LOSS,
    N,
    T,
    CTAS,
    one,
    K: tl.constexpr,
    BW: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
    PREFETCH_T: tl.constexpr,
):
    """The whole forward (K = 512): ``_cta_sum_kernel``'s program per CTA
    that also computes its rows' max and log-sum, so each slot is read from
    DRAM once. Its chunks c, c + CTAS, .. go in pairs, one row of the pair
    per warp: first the 2 R rows' stats (``_row_stats``), stored and read
    back by ``_terms``, then the two chunks' terms in order. PREFETCH_T
    loads the pair's ``t_TK`` first (it takes more registers)."""
    c = tl.program_id(0)
    R: tl.constexpr = 4 * BW // K
    num_full = N // (4 * BW)
    num_chunks = tl.cdiv(N, 4 * BW)
    my_chunks = tl.cdiv(num_chunks - c, CTAS)
    acc = tl.zeros([R, K], tl.float32)
    i = tl.arange(0, 2 * R)
    for j0 in range(0, my_chunks, 2):
        g0 = c + j0 * CTAS
        g1 = g0 + CTAS
        if PREFETCH_T:
            t0 = _chunk_t(T_, g0, N, K, R, True)
            t1 = _chunk_t(T_, g1, N, K, R, True)
        j = j0 + i // R
        rows = (c + j * CTAS) * R + i % R
        _row_stats(
            LOGITS, VALID, MAX, LOG_SUM, rows, (j < my_chunks) & (rows < T), one, K
        )
        # The stats' stores, read below by the CTA's other threads.
        tl.debug_barrier()
        if g0 < num_full:
            if not PREFETCH_T:
                t0 = _chunk_t(T_, g0, N, K, R, False)
            acc += _terms(
                LOGITS, VALID, t0, W, MAX, LOG_SUM, g0, N, K, R, MASS_WEIGHTED, False
            )
        else:
            if not PREFETCH_T:
                t0 = _chunk_t(T_, g0, N, K, R, True)
            acc += _terms(
                LOGITS, VALID, t0, W, MAX, LOG_SUM, g0, N, K, R, MASS_WEIGHTED, True
            )
        if g1 < num_full:
            if not PREFETCH_T:
                t1 = _chunk_t(T_, g1, N, K, R, False)
            acc += _terms(
                LOGITS, VALID, t1, W, MAX, LOG_SUM, g1, N, K, R, MASS_WEIGHTED, False
            )
        elif g1 < num_chunks:
            if not PREFETCH_T:
                t1 = _chunk_t(T_, g1, N, K, R, True)
            acc += _terms(
                LOGITS, VALID, t1, W, MAX, LOG_SUM, g1, N, K, R, MASS_WEIGHTED, True
            )
    _store_loss(acc, CTA_SUM, TICKETS, LOSS, c, CTAS, BW)


@triton.jit
def _slot_terms(valid, x, t, w, mx, log_sum, MASS_WEIGHTED: tl.constexpr):
    """``where(valid, xlogy(w, t) - w * log_q, 0)`` from the slots' logits
    ``x`` and their rows' max and log-sum (``t`` is ``w`` unless
    MASS_WEIGHTED)."""
    log_q = (x - mx) - log_sum
    if MASS_WEIGHTED:
        xlogy = _xlogy(w, t)
    else:
        # xlogy(t, t): a NaN t gives NaN through the product.
        xlogy = tl.where(t == 0, 0.0, t * libdevice.log(t))
    return tl.where(valid, xlogy - w * log_q, 0.0)


@triton.jit
def _row_stats_h(
    LOGITS, VALID, MAX, LOG_SUM, rows, row_ok, one, K: tl.constexpr, H: tl.constexpr
):
    """``_row_stats`` with H warps per row (``rows`` is ``[G]``, in a
    ``G H``-warp program). Warp h of a row holds iterations [h I, (h + 1) I)
    of its lane chains (I = K / 32 / H; lane l holds slots 32 i + l), so
    lane l's chain runs through the row's H warps in turn, each adding its
    slots in order onto the sum so far: the same chain, from +0."""
    I: tl.constexpr = K // 32 // H
    ii = tl.arange(0, I)[:, None, None, None]
    hh = tl.arange(0, H)[None, :, None, None]
    # [I, H, G, 32]: lane l of warp (h, g) holds slots 32 (h I + i) + l of row g.
    lanes = (
        (hh * I + ii) * 32
        + rows.to(tl.int64)[None, None, :, None] * K
        + tl.arange(0, 32)[None, None, None, :] * one
    )
    mask = row_ok[None, None, :, None]
    valid = tl.load(VALID + lanes, mask=mask, other=0) != 0
    x = tl.where(valid, tl.load(LOGITS + lanes, mask=mask, other=0.0), _NEG_INF)
    mx = tl.max(tl.max(tl.max(x, axis=0), axis=0), axis=1)
    e = libdevice.exp(x - mx[None, None, :, None])
    chain = tl.zeros_like(tl.max(tl.max(e, axis=0), axis=0))  # [G, 32]
    for h in tl.static_range(H):
        # Warp h's slots in order onto the chain so far (an in-thread
        # cumsum from chain + e_0), then its last partial sum.
        start = (hh == h) & (ii == 0)
        partial = tl.cumsum(tl.where(start, chain[None, None, :, :] + e, e), axis=0)
        end = (hh == h) & (ii == I - 1)
        chain = tl.sum(tl.sum(tl.where(end, partial, 0.0), axis=0), axis=0)
    # The butterfly over the 32 lanes.
    row_sum = tl.sum(chain, axis=1)
    tl.store(MAX + rows, mx, mask=row_ok)
    tl.store(LOG_SUM + rows, libdevice.log(row_sum), mask=row_ok)


@triton.jit
def _prefetch_l2(ptrs):
    """Prefetches the lines at ``ptrs`` into L2, holding no registers."""
    return tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [ptrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _row_terms(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    row,
    ok,
    cols,
    K: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
):
    """Row ``row``'s terms at ``cols`` (0 unless ``ok``)."""
    slots = row.to(tl.int64) * K + cols
    valid = tl.load(VALID + slots, mask=ok, other=0) != 0
    x = tl.load(LOGITS + slots, mask=ok, other=0.0)
    t = tl.load(T_ + slots, mask=ok, other=0.0)
    if MASS_WEIGHTED:
        w = tl.load(W + slots, mask=ok, other=0.0)
    else:
        w = t
    mx = tl.load(MAX + row, mask=ok, other=0.0)
    log_sum = tl.load(LOG_SUM + row, mask=ok, other=0.0)
    return _slot_terms(valid, x, t, w, mx, log_sum, MASS_WEIGHTED)


@triton.jit(do_not_specialize=["one"])
def _rows_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    CTA_SUM,
    TICKETS,
    LOSS,
    T,
    CTAS,
    one,
    K: tl.constexpr,
    H: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
):
    """The whole forward at K = 2048, where a chunk of ATen's sum (4 x 512
    slots) is one row, for CTAs of few rows (small T): CTA c adds rows c,
    c + CTAS, .. in order, 4 at a time (a 4 H-warp program). First the 4
    rows' stats (``_row_stats_h``), stored and read back after a barrier,
    then each row's terms. The rows' ``t`` is prefetched into L2 first."""
    c = tl.program_id(0)
    my_rows = tl.cdiv(T - c, CTAS)
    gi = tl.arange(0, 4)
    # [K / 4, 4]: ATen's thread x holds slots 4 x .. 4 x + 3 of a row.
    cols = tl.arange(0, K // 4)[:, None] * 4 + tl.arange(0, 4)[None, :]
    acc = tl.zeros([K // 4, 4], tl.float32)
    for j0 in range(0, my_rows, 4):
        rows = c + (j0 + gi) * CTAS
        row_ok = j0 + gi < my_rows
        lines = rows.to(tl.int64)[:, None] * K + tl.arange(0, K // 32)[None, :] * 32
        _prefetch_l2(T_ + lines)
        if MASS_WEIGHTED:
            _prefetch_l2(W + lines)
        _row_stats_h(LOGITS, VALID, MAX, LOG_SUM, rows, row_ok, one, K, H)
        # The stats' stores, read below by the CTA's other threads.
        tl.debug_barrier()
        for r in tl.static_range(4):
            acc += _row_terms(
                LOGITS,
                VALID,
                T_,
                W,
                MAX,
                LOG_SUM,
                c + (j0 + r) * CTAS,
                j0 + r < my_rows,
                cols,
                K,
                MASS_WEIGHTED,
            )
    _store_loss(acc, CTA_SUM, TICKETS, LOSS, c, CTAS, K // 4, True)


@triton.jit
def _chunks_sum(
    TERMS, c, CTAS, N, cols, my_chunks, CH: tl.constexpr, FEW: tl.constexpr
):
    """``acc`` (``cols``' shape): CTA c's chunks c, c + CTAS, .. of TERMS
    (CH slots each, ``my_chunks`` of them) added at ``cols`` in order from
    +0, 4 chunks at a time (their loads at once; FEW: at most 4 chunks,
    without a loop). The last chunk can end past slot N: its slots past N
    add +0, as ATen adds nothing there."""
    nfull = N // CH  # chunks that end by slot N
    my_full = tl.maximum(tl.cdiv(nfull - c, CTAS), 0)
    acc = tl.zeros(cols.shape, tl.float32)
    if FEW:
        for j in tl.static_range(4):
            base = TERMS + (c + j * CTAS).to(tl.int64) * CH
            acc += tl.load(
                base + cols, mask=j < my_full, other=0.0, cache_modifier=".cg"
            )
    else:
        for j0 in tl.range(0, my_full, 4, num_stages=1):
            for j in tl.static_range(4):
                base = TERMS + (c + (j0 + j) * CTAS).to(tl.int64) * CH
                acc += tl.load(
                    base + cols, mask=j0 + j < my_full, other=0.0, cache_modifier=".cg"
                )
    if my_chunks > my_full:
        lim = N - nfull * CH
        base = TERMS + nfull.to(tl.int64) * CH
        acc += tl.load(base + cols, mask=cols < lim, other=0.0, cache_modifier=".cg")
    return acc


@triton.jit
def _finish(TERMS, COUNTERS, PART, LOSS, f, NP, N, BW: tl.constexpr, FIN: tl.constexpr):
    """Finisher f of FIN, when ATen's sum has one CTA: waits for the NP row
    programs' terms, adds every chunk at its threads x in [f L, (f + 1) L)
    (L = BW / FIN) in order, chains each thread's 4 accumulators and stores
    them to PART; the last finisher to finish runs the CTA's halving tree
    over PART into LOSS and zeroes both counters for the next launch."""
    L: tl.constexpr = BW // FIN
    cols = (f * L + tl.arange(0, L))[:, None] * 4 + tl.arange(0, 4)[None, :]
    # Every row program is resident or done while a finisher (a later
    # program) waits: the grid fits on the GPU at once
    # (_FINISH_PROGRAMS_PER_SM).
    done = tl.load(COUNTERS, volatile=True)
    while done < NP:
        done = tl.load(COUNTERS, volatile=True)
    tl.atomic_add(COUNTERS, 0, sem="acquire", scope="gpu")
    tl.debug_barrier()
    acc = _chunks_sum(TERMS, 0, 1, N, cols, tl.cdiv(N, 4 * BW), 4 * BW, False)
    lanes = lane_chain(tl.reshape(acc, [1, 4 * L]), 1, L, 4)
    tl.store(PART + f * L + tl.arange(0, L)[None, :], lanes)
    tl.debug_barrier()
    if tl.atomic_add(COUNTERS + 1, 1, sem="acq_rel", scope="gpu") == FIN - 1:
        tl.store(COUNTERS, 0)
        tl.store(COUNTERS + 1, 0)
        v = tl.load(PART + tl.arange(0, BW), cache_modifier=".cg")
        tl.store(LOSS, tl.reshape(tree(tl.reshape(v, [1, BW]), 1, BW), []))


@triton.jit(do_not_specialize=["one"])
def _row_programs_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    TERMS,
    CTA_SUM,
    COUNTERS,
    LOSS,
    PART,
    T,
    CTAS,
    MAX_CTAS,
    one,
    K: tl.constexpr,
    BW: tl.constexpr,
    H: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
    FEW_CHUNKS: tl.constexpr,
    FIN: tl.constexpr,
):
    """The whole forward, one program per row (T programs), plus FIN
    finishers when ATen's sum has one CTA (FIN = 0: none). ATen's chunk g
    (4 BW slots) is rows g R .. g R + R - 1 (R = 4 BW / K), and CTA c adds
    chunks c, c + CTAS, ... Row r: its max and log-sum (``_row_stats_h``'s,
    H warps), then its terms, stored to TERMS. Without finishers, the last
    of a CTA's row programs to finish adds the CTA's chunks in order (ATen's
    thread x adds slots 4 x .. 4 x + 3 of each), a chunk past the CTA's
    last adding +0 (as ``_rows_kernel``'s), then runs the CTA's tree; the
    last CTA the combine. Each last program zeroes its counter for the next
    launch. With finishers (``_finish``), the row programs only count."""
    r = tl.program_id(0)
    # The slots: int32, as this kernel runs up to 1024 tokens (_row_programs).
    N = T * K
    if FIN > 0:
        if r >= T:
            _finish(TERMS, COUNTERS, PART, LOSS, r - T, T, N, BW, FIN)
            return
    R: tl.constexpr = 4 * BW // K
    c = (r // R) % CTAS
    I: tl.constexpr = K // 32 // H
    ii = tl.arange(0, I)[:, None, None, None]
    hh = tl.arange(0, H)[None, :, None, None]
    # [I, H, 1, 32]: lane l of warp h holds slots 32 (h I + i) + l of the
    # row, which starts at slot ``base`` (int64).
    base = r.to(tl.int64) * K
    lanes = (hh * I + ii) * 32 + tl.arange(0, 32)[None, None, None, :] * one
    valid = tl.load(VALID + base + lanes) != 0
    logits = tl.load(LOGITS + base + lanes)
    t = tl.load(T_ + base + lanes)
    if MASS_WEIGHTED:
        w = tl.load(W + base + lanes)
    else:
        w = t
    x = tl.where(valid, logits, _NEG_INF)
    mx = tl.max(tl.max(tl.max(x, axis=0), axis=0), axis=1)
    e = libdevice.exp(x - mx[None, None, :, None])
    chain = tl.zeros_like(tl.max(tl.max(e, axis=0), axis=0))  # [1, 32]
    for h in tl.static_range(H):
        # Warp h's slots in order onto the chain so far, as _row_stats_h.
        start = (hh == h) & (ii == 0)
        partial = tl.cumsum(tl.where(start, chain[None, None, :, :] + e, e), axis=0)
        end = (hh == h) & (ii == I - 1)
        chain = tl.sum(tl.sum(tl.where(end, partial, 0.0), axis=0), axis=0)
    # The butterfly over the 32 lanes.
    log_sum = libdevice.log(tl.sum(chain, axis=1))
    tl.store(MAX + r + tl.arange(0, 1), mx)
    tl.store(LOG_SUM + r + tl.arange(0, 1), log_sum)
    terms = _slot_terms(
        valid,
        logits,
        t,
        w,
        mx[None, None, :, None],
        log_sum[None, None, :, None],
        MASS_WEIGHTED,
    )
    tl.store(TERMS + base + lanes, terms)
    tl.debug_barrier()
    if FIN > 0:
        tl.atomic_add(COUNTERS, 1, sem="release", scope="gpu")
        return
    # CTA c's rows: R per chunk it holds, fewer in a partial last chunk.
    nfull = T // R
    rows = tl.maximum(tl.cdiv(nfull - c, CTAS), 0) * R
    rows += tl.where(nfull % CTAS == c, T % R, 0)
    if tl.atomic_add(COUNTERS + c, 1, sem="acq_rel", scope="gpu") == rows - 1:
        tl.store(COUNTERS + c, 0)
        # [BW, 4]: ATen's thread x holds slots 4 x .. 4 x + 3 of a chunk.
        cols = tl.arange(0, BW)[:, None] * 4 + tl.arange(0, 4)[None, :]
        my_chunks = tl.cdiv(tl.cdiv(N, 4 * BW) - c, CTAS)
        acc = _chunks_sum(TERMS, c, CTAS, N, cols, my_chunks, 4 * BW, FEW_CHUNKS)
        total = tl.reshape(cta_sum(acc, BW), [])
        if CTAS == 1:
            tl.store(LOSS, total)
        else:
            tl.store(CTA_SUM + c, total)
            tl.debug_barrier()
            last = tl.atomic_add(COUNTERS + MAX_CTAS, 1, sem="acq_rel", scope="gpu")
            if last == CTAS - 1:
                tl.store(COUNTERS + MAX_CTAS, 0)
                # combine's order, as _store_loss writes it.
                tt = tl.arange(0, BW)
                sums = tl.zeros([BW], tl.float32)
                for k in tl.range(0, CTAS, BW):
                    sums = sums + tl.load(
                        CTA_SUM + k + tt,
                        mask=k + tt < CTAS,
                        other=0.0,
                        cache_modifier=".cg",
                    )
                loss = tree(tl.reshape(sums, [1, BW]), 1, BW)
                tl.store(LOSS, tl.reshape(loss, []))


@triton.jit
def _lane_tile(LOGITS, VALID, base, k, one, TI: tl.constexpr):
    """Iterations [TI k, TI (k + 1)) of a row's lane chains, ``[TI, 32]``
    (lane l holds slots 32 i + l): the logits, -inf in invalid slots (whose
    logits aren't read), and the tile's last valid slot (-1 for none)."""
    it = k * TI + tl.arange(0, TI)[:, None]
    lanes = it * 32 + tl.arange(0, 32)[None, :] * one
    valid = tl.load(VALID + base + lanes) != 0
    x = tl.load(LOGITS + base + lanes, mask=valid, other=_NEG_INF)
    lane_last = tl.max(tl.where(valid, it, -1), axis=0)
    last = tl.max(tl.where(lane_last >= 0, lane_last * 32 + tl.arange(0, 32), -1))
    return x, last


@triton.jit
def _chain_tile(x, mx, chain, TI: tl.constexpr):
    """Each lane's chain continued over a tile's ``exp(x - mx)``, in order:
    an in-thread cumsum from chain + e_0, then its last partial sum."""
    e = libdevice.exp(x - mx)
    i = tl.arange(0, TI)[:, None]
    partial = tl.cumsum(tl.where(i == 0, chain[None, :] + e, e), axis=0)
    return tl.sum(tl.where(i == TI - 1, partial, 0.0), axis=0)


@triton.jit(do_not_specialize=["one"])
def _row_stats_2048_kernel(LOGITS, VALID, MAX, LOG_SUM, LAST, one, K: tl.constexpr):
    """One row per program (one warp), K = 2048: ``_row_stats``'s max and
    log-sum, in 4 tiles of 16 iterations, and the row's last valid slot
    (-1 for none) for ``_block_sum_kernel``. A tile past the last valid slot
    adds exp(-inf - max) to its lanes' chains: +0, which changes no sum, or
    NaN if the max is -inf, when every slot is -inf and the first tile has
    already made every chain NaN; so it is skipped. (A row with no valid
    slot then gets log(0), not NaN: nothing reads it.)"""
    tl.static_assert(K == 2048)
    TI: tl.constexpr = 16
    row = tl.program_id(0)
    base = row.to(tl.int64) * K
    x0, last0 = _lane_tile(LOGITS, VALID, base, 0, one, TI)
    x1, last1 = _lane_tile(LOGITS, VALID, base, 1, one, TI)
    x2, last2 = _lane_tile(LOGITS, VALID, base, 2, one, TI)
    x3, last3 = _lane_tile(LOGITS, VALID, base, 3, one, TI)
    last = tl.maximum(tl.maximum(last0, last1), tl.maximum(last2, last3))
    mx = tl.maximum(
        tl.maximum(tl.max(tl.max(x0, axis=0)), tl.max(tl.max(x1, axis=0))),
        tl.maximum(tl.max(tl.max(x2, axis=0)), tl.max(tl.max(x3, axis=0))),
    )
    chain = tl.zeros([32], tl.float32)
    if last >= 0:
        chain = _chain_tile(x0, mx, chain, TI)
    if last >= 32 * TI:
        chain = _chain_tile(x1, mx, chain, TI)
    if last >= 64 * TI:
        chain = _chain_tile(x2, mx, chain, TI)
    if last >= 96 * TI:
        chain = _chain_tile(x3, mx, chain, TI)
    tl.store(MAX + row, mx)
    tl.store(LOG_SUM + row, libdevice.log(tl.sum(chain, axis=0)))
    tl.store(LAST + row, last)


@triton.jit
def _cta_rows_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    LAST,
    CTA_SUM,
    TICKETS,
    LOSS,
    T,
    CTAS,
    K: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
):
    """ATen's CTA c (rows c, c + CTAS, .., one per chunk at K = 2048) in
    one program, for CTAs of few rows: each row's terms in order, read only
    in 4-vectors up to the row's last valid slot (``LAST``; the rest are
    +0, which ATen adds), the next row's last slot loaded a row ahead; then
    ``_store_loss``."""
    c = tl.program_id(0)
    my_rows = tl.cdiv(T - c, CTAS)
    # [K / 4, 4]: ATen's thread x holds slots 4 x .. 4 x + 3 of a row.
    v4 = tl.arange(0, K // 4)[:, None] * 4
    cols = v4 + tl.arange(0, 4)[None, :]
    acc = tl.zeros([K // 4, 4], tl.float32)
    last = tl.load(LAST + c)
    for j in range(0, my_rows):
        row = c + j * CTAS
        ok = v4 <= last
        slots = row.to(tl.int64) * K + cols
        valid = tl.load(VALID + slots, mask=ok, other=0) != 0
        x = tl.load(LOGITS + slots, mask=ok, other=0.0)
        t = tl.load(T_ + slots, mask=ok, other=0.0)
        if MASS_WEIGHTED:
            w = tl.load(W + slots, mask=ok, other=0.0)
        else:
            w = t
        mx = tl.load(MAX + row, mask=last >= 0, other=0.0)
        log_sum = tl.load(LOG_SUM + row, mask=last >= 0, other=0.0)
        last = tl.load(LAST + row + CTAS, mask=j + 1 < my_rows, other=-1)
        acc += _slot_terms(valid, x, t, w, mx, log_sum, MASS_WEIGHTED)
    _store_loss(acc, CTA_SUM, TICKETS, LOSS, c, CTAS, K // 4, True)


@triton.jit
def _block_slots(
    LOGITS, VALID, T_, W, row, ok, cols, K: tl.constexpr, MASS_WEIGHTED: tl.constexpr
):
    """Row ``row``'s ``(valid, x, t, w)`` at ``cols``, read only if ``ok``."""
    slots = row.to(tl.int64) * K + cols
    valid = tl.load(VALID + slots, mask=ok, other=0) != 0
    x = tl.load(LOGITS + slots, mask=ok, other=0.0)
    t = tl.load(T_ + slots, mask=ok, other=0.0)
    if MASS_WEIGHTED:
        w = tl.load(W + slots, mask=ok, other=0.0)
    else:
        w = t
    return valid, x, t, w


@triton.jit
def _block_sum_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    LAST,
    PART,
    CTA_SUM,
    COUNTERS,
    LOSS,
    T,
    CTAS,
    MAX_CTAS,
    K: tl.constexpr,
    BS: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
):
    """ATen's CTA c (rows c, c + CTAS, .., one per chunk at K = 2048) split
    by slots: program (c, b) adds slots [BS b, BS (b + 1)) of the CTA's
    rows in order, 4 rows at a time (their slots read at once), and skips a
    row with no valid slot there (``LAST``): its terms are 0. Its threads'
    ``((a0 + a1) + a2) + a3`` go to PART; the CTA's last program to finish
    runs the CTA's halving tree, and the last CTA the combine, as ATen's.
    Each last program zeroes its counter for the next launch."""
    NB: tl.constexpr = K // BS
    THREADS: tl.constexpr = K // 4
    pid = tl.program_id(0)
    c = pid // NB
    b = pid % NB
    lo = b * BS
    my_rows = tl.cdiv(T - c, CTAS)
    cols = lo + tl.arange(0, BS // 4)[:, None] * 4 + tl.arange(0, 4)[None, :]
    acc = tl.zeros([BS // 4, 4], tl.float32)
    for j0 in range(0, my_rows, 4):
        r0 = c + j0 * CTAS
        r1 = r0 + CTAS
        r2 = r1 + CTAS
        r3 = r2 + CTAS
        k0 = j0 < my_rows
        k1 = j0 + 1 < my_rows
        k2 = j0 + 2 < my_rows
        k3 = j0 + 3 < my_rows
        a0 = k0 & (tl.load(LAST + r0, mask=k0, other=-1) >= lo)
        a1 = k1 & (tl.load(LAST + r1, mask=k1, other=-1) >= lo)
        a2 = k2 & (tl.load(LAST + r2, mask=k2, other=-1) >= lo)
        a3 = k3 & (tl.load(LAST + r3, mask=k3, other=-1) >= lo)
        v0, x0, t0, w0 = _block_slots(
            LOGITS, VALID, T_, W, r0, a0, cols, K, MASS_WEIGHTED
        )
        v1, x1, t1, w1 = _block_slots(
            LOGITS, VALID, T_, W, r1, a1, cols, K, MASS_WEIGHTED
        )
        v2, x2, t2, w2 = _block_slots(
            LOGITS, VALID, T_, W, r2, a2, cols, K, MASS_WEIGHTED
        )
        v3, x3, t3, w3 = _block_slots(
            LOGITS, VALID, T_, W, r3, a3, cols, K, MASS_WEIGHTED
        )
        m0 = tl.load(MAX + r0, mask=a0, other=0.0)
        m1 = tl.load(MAX + r1, mask=a1, other=0.0)
        m2 = tl.load(MAX + r2, mask=a2, other=0.0)
        m3 = tl.load(MAX + r3, mask=a3, other=0.0)
        s0 = tl.load(LOG_SUM + r0, mask=a0, other=0.0)
        s1 = tl.load(LOG_SUM + r1, mask=a1, other=0.0)
        s2 = tl.load(LOG_SUM + r2, mask=a2, other=0.0)
        s3 = tl.load(LOG_SUM + r3, mask=a3, other=0.0)
        if a0:
            acc += _slot_terms(v0, x0, t0, w0, m0, s0, MASS_WEIGHTED)
        if a1:
            acc += _slot_terms(v1, x1, t1, w1, m1, s1, MASS_WEIGHTED)
        if a2:
            acc += _slot_terms(v2, x2, t2, w2, m2, s2, MASS_WEIGHTED)
        if a3:
            acc += _slot_terms(v3, x3, t3, w3, m3, s3, MASS_WEIGHTED)
    # Thread x's ((a0 + a1) + a2) + a3, x in [BS b / 4, BS (b + 1) / 4).
    lanes = lane_chain(tl.reshape(acc, [1, BS]), 1, BS // 4, 4)
    part = PART + c * THREADS + b * (BS // 4) + tl.arange(0, BS // 4)[None, :]
    tl.store(part, lanes)
    tl.debug_barrier()
    if tl.atomic_add(COUNTERS + c, 1, sem="acq_rel", scope="gpu") == NB - 1:
        tl.store(COUNTERS + c, 0)
        v = tl.load(PART + c * THREADS + tl.arange(0, THREADS), cache_modifier=".cg")
        total = tl.reshape(tree(tl.reshape(v, [1, THREADS]), 1, THREADS), [])
        if CTAS == 1:
            tl.store(LOSS, total)
        else:
            tl.store(CTA_SUM + c, total)
            tl.debug_barrier()
            last_cta = MAX_CTAS
            if (
                tl.atomic_add(COUNTERS + last_cta, 1, sem="acq_rel", scope="gpu")
                == CTAS - 1
            ):
                tl.store(COUNTERS + last_cta, 0)
                # combine's order (thread t adds CTAs t, t + THREADS, .. from
                # +0, then a halving tree), as _store_loss writes it.
                t = tl.arange(0, THREADS)
                sums = tl.zeros([THREADS], tl.float32)
                for k in tl.range(0, CTAS, THREADS):
                    sums = sums + tl.load(
                        CTA_SUM + k + t,
                        mask=k + t < CTAS,
                        other=0.0,
                        cache_modifier=".cg",
                    )
                loss = tree(tl.reshape(sums, [1, THREADS]), 1, THREADS)
                tl.store(LOSS, tl.reshape(loss, []))


@triton.jit
def _terms_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    MAX,
    LOG_SUM,
    OUT,
    N,
    K: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
):
    """Chunk g's terms, written out (the sum past 2^29 slots)."""
    g = tl.program_id(0).to(tl.int64)
    R: tl.constexpr = 2048 // K
    t = _chunk_t(T_, g, N, K, R, True)
    terms = _terms(LOGITS, VALID, t, W, MAX, LOG_SUM, g, N, K, R, MASS_WEIGHTED, True)
    rr = tl.arange(0, R)
    slots = g * 2048 + rr[:, None] * K + tl.arange(0, K)[None, :]
    tl.store(OUT + slots, terms, mask=slots < N)


@triton.jit(do_not_specialize=["one"])
def _backward_kernel(
    LOGITS,
    VALID,
    W,
    MAX,
    LOG_SUM,
    GRAD,
    GRAD_LOGITS,
    one,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """K <= 1024, one row per program (one warp)."""
    row = tl.program_id(0).to(tl.int64)
    base = row * K
    NUM_ITERS: tl.constexpr = K // 32
    neg_grad = -tl.load(GRAD)
    mx = tl.load(MAX + row)
    log_sum = tl.load(LOG_SUM + row)
    lanes = lane_offsets(one, NUM_ITERS)
    valid = tl.load(VALID + base + lanes) != 0
    row_sum = lane_sum(
        tl.where(valid, neg_grad * tl.load(W + base + lanes), 0.0), NUM_ITERS
    )
    offs = tl.arange(0, CHUNK)
    for c in tl.static_range(0, K, CHUNK):
        slots = base + c + offs
        # log_softmax's output and output gradient, masked once below.
        log_q = (tl.load(LOGITS + slots) - mx) - log_sum
        g_slot = neg_grad * tl.load(W + slots)
        grad = tl.fma(-libdevice.exp(log_q), row_sum, g_slot)
        tl.store(GRAD_LOGITS + slots, tl.where(tl.load(VALID + slots) != 0, grad, 0.0))


@triton.jit
def _half_row_grad(LOGITS, VALID, W, base, v4, neg_grad):
    """Half a row (1024 slots as ``[256, 4]``): its valid mask, logits and
    log_softmax output gradient ``where(valid, -g * w, 0)``. w and the
    logits are read only in 4-vectors with a valid slot (the loads stay 16
    bytes wide; the others' gradients are 0)."""
    valid = tl.load(VALID + base + v4) != 0
    any4 = (tl.max(valid.to(tl.int32), axis=1) != 0)[:, None]
    w = tl.load(W + base + v4, mask=any4, other=0.0)
    x = tl.load(LOGITS + base + v4, mask=any4, other=0.0)
    return valid, x, tl.where(valid, neg_grad * w, 0.0)


@triton.jit
def _backward_2048_kernel(LOGITS, VALID, W, MAX, LOG_SUM, GRAD, GRAD_LOGITS):
    """K = 2048, one row per program (8 warps: 256 lanes, lane t holding
    the row's 4-vectors t and t + 256), each slot read once."""
    row = tl.program_id(0).to(tl.int64)
    base = row * 2048
    neg_grad = -tl.load(GRAD)
    mx = tl.load(MAX + row)
    log_sum = tl.load(LOG_SUM + row)
    v4 = tl.arange(0, 256)[:, None] * 4 + tl.arange(0, 4)[None, :]
    valid_a, x_a, g_a = _half_row_grad(LOGITS, VALID, W, base, v4, neg_grad)
    valid_b, x_b, g_b = _half_row_grad(LOGITS, VALID, W, base + 1024, v4, neg_grad)
    acc = add_vectors(tl.zeros([256], tl.float32), g_a, 256)
    row_sum = tl.sum(add_vectors(acc, g_b, 256), axis=0)
    # log_softmax's output is read only in valid slots: (x - max) - log_sum.
    grad_a = tl.fma(-libdevice.exp((x_a - mx) - log_sum), row_sum, g_a)
    tl.store(GRAD_LOGITS + base + v4, tl.where(valid_a, grad_a, 0.0))
    grad_b = tl.fma(-libdevice.exp((x_b - mx) - log_sum), row_sum, g_b)
    tl.store(GRAD_LOGITS + base + 1024 + v4, tl.where(valid_b, grad_b, 0.0))


def covers(p_TK, t_TK, logits_TK, slot_valid_TK) -> bool:
    """Whether these kernels take the inputs: contiguous fp32 p, t and logits
    and a bool slot_valid, all [T, K] with T >= 1 and K in NUM_SLOTS, and no
    gradient for p and t."""
    return (
        logits_TK.dim() == 2
        and all(x.shape == logits_TK.shape for x in (p_TK, t_TK, slot_valid_TK))
        and all(x.dtype == torch.float32 for x in (p_TK, t_TK, logits_TK))
        and slot_valid_TK.dtype == torch.bool
        and logits_TK.shape[1] in NUM_SLOTS
        and logits_TK.shape[0] >= 1
        and all(x.is_contiguous() for x in (p_TK, t_TK, logits_TK, slot_valid_TK))
        and not (p_TK.requires_grad or t_TK.requires_grad)
    )


# Launch shapes only, tuned on GB300: rows per program of the row stats
# kernel, warps per program of the CTA sum kernel (K = 1024, and K = 2048
# past MAX_VALUES slots).
_STATS_ROWS = {512: 2, 1024: 1, 2048: 1}
_SUM_WARPS = {1024: 8, 2048: 16}
# The K that runs in one kernel (_fused_kernel); larger K run the row stats
# and CTA sum kernels, which are faster there.
_FUSED_SLOTS = 512
# K = 2048: 2 to _ROW_PROGRAMS_TOKENS tokens run _row_programs_kernel,
# with _ROW_PROGRAMS_H warps per row (from ~192 tokens its terms' round trip
# through L2 costs about what spreading the rows over more SMs saves, and a
# single row has nothing to spread); else CTAs of up to _ROWS_MAX rows run
# _rows_kernel, with
# _ROWS_H warps per row for the stats; more rows per CTA run
# _row_stats_2048_kernel, then _cta_rows_kernel up to _CTA_ROWS_MAX rows
# per CTA (~4.8k tokens; there the block programs' extra waves and tickets
# cost more than their skipping saves when most slots are valid), else
# _block_sum_kernel, which takes slots in blocks of _BLOCK with
# _BLOCK_WARPS warps.
_ROW_PROGRAMS_TOKENS = 128
_ROW_PROGRAMS_H = 4
# K = 512 and 1024: up to _ROW_PROGRAMS_TOKENS_SMALL_K tokens run
# _row_programs_kernel too (at ~2k tokens the existing kernels are as
# fast). When ATen's sum has one CTA of more than 4 chunks and there are at
# least _FINISH_MIN_TOKENS rows, the row programs hand the sum to
# _FINISHERS finishers (one program adding every chunk is slower there;
# with fewer rows, faster), as long as every program fits on the GPU at
# once: at most _FINISH_PROGRAMS_PER_SM programs per SM (2 programs of 4
# warps fit on any SM; the finishers wait for the row programs). One CTA
# means under 256 tokens, 304 programs on GB300.
_ROW_PROGRAMS_TOKENS_SMALL_K = 1024
_FINISHERS = 16
_FINISH_MIN_TOKENS = 32
_FINISH_PROGRAMS_PER_SM = 2
_ROWS_MAX = 4
_CTA_ROWS_MAX = 8
_ROWS_H = 2
_BLOCK = 512
_BLOCK_WARPS = 4

_COUNTERS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _counters(device: torch.device) -> torch.Tensor:
    """The K = 2048 kernels' ticket counters, zero between launches (the
    kernels reset them): one per CTA plus the last CTA's, for the most CTAs
    a launch takes (``MAX_VALUES`` slots). One buffer per device and stream,
    as launches on one stream don't overlap; a zeroed buffer per launch would
    cost a memset. A CUDA graph captured before its stream has one zeroes its
    own at each replay."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _COUNTERS:
        counters = torch.zeros(
            config(MAX_VALUES, device).ctas + 1, device=device, dtype=torch.int32
        )
        if torch.cuda.is_current_stream_capturing():
            return counters
        _COUNTERS[key] = counters
    return _COUNTERS[key]


def _row_programs(
    t_TK, w_TK, logits_TK, slot_valid_TK, max_T, log_sum_T, *, mass_weighted
):
    """``forward``'s loss by ``_row_programs_kernel``."""
    num_tokens, num_slots = logits_TK.shape
    device = logits_TK.device
    f32 = {"device": device, "dtype": torch.float32}
    bw, ctas = config(num_tokens * num_slots, device)
    chunks = triton.cdiv(num_tokens * num_slots, 4 * bw)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    fin = 0
    if (
        ctas == 1
        and chunks > 4
        and _FINISH_MIN_TOKENS <= num_tokens
        and num_tokens + _FINISHERS <= _FINISH_PROGRAMS_PER_SM * sms
    ):
        fin = _FINISHERS
    loss = torch.empty((), **f32)
    counters = _counters(device)
    _row_programs_kernel[(num_tokens + fin,)](
        logits_TK,
        slot_valid_TK,
        t_TK,
        w_TK,
        max_T,
        log_sum_T,
        torch.empty(num_tokens, num_slots, **f32),
        torch.empty(ctas, **f32),
        counters,
        loss,
        torch.empty(bw, **f32),
        num_tokens,
        ctas,
        counters.numel() - 1,
        1,
        K=num_slots,
        BW=bw,
        H=_ROW_PROGRAMS_H,
        MASS_WEIGHTED=mass_weighted,
        FEW_CHUNKS=triton.cdiv(chunks, ctas) <= 4,
        FIN=fin,
        num_warps=_ROW_PROGRAMS_H,
        **_OPTIONS,
    )
    return loss


def _forward_2048(
    t_TK, w_TK, logits_TK, slot_valid_TK, max_T, log_sum_T, *, mass_weighted
):
    """``forward`` at K = 2048, up to ``MAX_VALUES`` slots."""
    num_tokens, num_slots = logits_TK.shape
    if 2 <= num_tokens <= _ROW_PROGRAMS_TOKENS:
        return _row_programs(
            t_TK,
            w_TK,
            logits_TK,
            slot_valid_TK,
            max_T,
            log_sum_T,
            mass_weighted=mass_weighted,
        )
    device = logits_TK.device
    f32 = {"device": device, "dtype": torch.float32}
    ctas = config(num_tokens * num_slots, device).ctas
    loss = torch.empty((), **f32)
    counters = _counters(device)
    if triton.cdiv(num_tokens, ctas) <= _ROWS_MAX:
        _rows_kernel[(ctas,)](
            logits_TK,
            slot_valid_TK,
            t_TK,
            w_TK,
            max_T,
            log_sum_T,
            torch.empty(ctas, **f32),
            counters,
            loss,
            num_tokens,
            ctas,
            1,
            K=num_slots,
            H=_ROWS_H,
            MASS_WEIGHTED=mass_weighted,
            num_warps=4 * _ROWS_H,
            **_OPTIONS,
        )
        return loss
    last_T = torch.empty(num_tokens, device=device, dtype=torch.int32)
    _row_stats_2048_kernel[(num_tokens,)](
        logits_TK,
        slot_valid_TK,
        max_T,
        log_sum_T,
        last_T,
        1,
        K=num_slots,
        num_warps=1,
        **_OPTIONS,
    )
    if triton.cdiv(num_tokens, ctas) <= _CTA_ROWS_MAX:
        _cta_rows_kernel[(ctas,)](
            logits_TK,
            slot_valid_TK,
            t_TK,
            w_TK,
            max_T,
            log_sum_T,
            last_T,
            torch.empty(ctas, **f32),
            counters[-1:],
            loss,
            num_tokens,
            ctas,
            K=num_slots,
            MASS_WEIGHTED=mass_weighted,
            num_warps=num_slots // 128,
            **_OPTIONS,
        )
        return loss
    _block_sum_kernel[(ctas * (num_slots // _BLOCK),)](
        logits_TK,
        slot_valid_TK,
        t_TK,
        w_TK,
        max_T,
        log_sum_T,
        last_T,
        torch.empty(ctas * num_slots // 4, **f32),
        torch.empty(ctas, **f32),
        counters,
        loss,
        num_tokens,
        ctas,
        counters.numel() - 1,
        K=num_slots,
        BS=_BLOCK,
        MASS_WEIGHTED=mass_weighted,
        num_warps=_BLOCK_WARPS,
        **_OPTIONS,
    )
    return loss


def forward(p_TK, t_TK, logits_TK, slot_valid_TK, *, mass_weighted: bool):
    """``(loss, max_T, log_sum_T)``: the summed KL, then each row's
    log_softmax max and log-sum, which ``backward`` takes."""
    num_tokens, num_slots = logits_TK.shape
    n = num_tokens * num_slots
    f32 = dict(device=logits_TK.device, dtype=torch.float32)
    max_T, log_sum_T = torch.empty(num_tokens, **f32), torch.empty(num_tokens, **f32)
    w_TK = p_TK if mass_weighted else t_TK
    if num_slots <= 1024 and num_tokens <= _ROW_PROGRAMS_TOKENS_SMALL_K:
        loss = _row_programs(
            t_TK,
            w_TK,
            logits_TK,
            slot_valid_TK,
            max_T,
            log_sum_T,
            mass_weighted=mass_weighted,
        )
        return loss, max_T, log_sum_T
    if num_slots == _FUSED_SLOTS and n <= MAX_VALUES:
        bw, ctas = config(n, logits_TK.device)
        loss = torch.empty((), **f32)
        sms = torch.cuda.get_device_properties(logits_TK.device).multi_processor_count
        _fused_kernel[(ctas,)](
            logits_TK,
            slot_valid_TK,
            t_TK,
            w_TK,
            max_T,
            log_sum_T,
            torch.empty(ctas, **f32),
            torch.zeros((), device=logits_TK.device, dtype=torch.int32),
            loss,
            n,
            num_tokens,
            ctas,
            1,
            K=num_slots,
            BW=bw,
            MASS_WEIGHTED=mass_weighted,
            # Launch shape only: the prefetch's registers leave room for 2
            # CTAs per SM, so only while every CTA fits at once.
            PREFETCH_T=ctas <= 2 * sms,
            num_warps=8 * bw // num_slots,  # 2 R: one row of a chunk pair each
            **_OPTIONS,
        )
        return loss, max_T, log_sum_T
    if num_slots == 2048 and n <= MAX_VALUES:
        loss = _forward_2048(
            t_TK,
            w_TK,
            logits_TK,
            slot_valid_TK,
            max_T,
            log_sum_T,
            mass_weighted=mass_weighted,
        )
        return loss, max_T, log_sum_T
    tickets = torch.empty((), device=logits_TK.device, dtype=torch.int32)
    rows = _STATS_ROWS[num_slots]
    _row_stats_kernel[(triton.cdiv(num_tokens, rows),)](
        logits_TK,
        slot_valid_TK,
        max_T,
        log_sum_T,
        tickets,
        num_tokens,
        1,
        K=num_slots,
        ROWS=rows,
        num_warps=rows,
        **_OPTIONS,
    )
    if n > MAX_VALUES:
        out_TK = torch.empty_like(logits_TK)
        _terms_kernel[(triton.cdiv(n, 2048),)](
            logits_TK,
            slot_valid_TK,
            t_TK,
            w_TK,
            max_T,
            log_sum_T,
            out_TK,
            n,
            K=num_slots,
            MASS_WEIGHTED=mass_weighted,
            num_warps=4,
            **_OPTIONS,
        )
        # The same ATen sum over every slot as native's.
        return out_TK.sum(), max_T, log_sum_T
    bw, ctas = config(n, logits_TK.device)
    loss = torch.empty((), **f32)
    _cta_sum_kernel[(ctas,)](
        logits_TK,
        slot_valid_TK,
        t_TK,
        w_TK,
        max_T,
        log_sum_T,
        torch.empty(ctas, **f32),
        tickets,
        loss,
        n,
        ctas,
        K=num_slots,
        BW=bw,
        MASS_WEIGHTED=mass_weighted,
        num_warps=min(_SUM_WARPS[num_slots], bw // 32),
        **_OPTIONS,
    )
    return loss, max_T, log_sum_T


def backward(grad, w_TK, logits_TK, slot_valid_TK, max_T, log_sum_T):
    """``logits_TK``'s gradient for the loss's gradient ``grad``; ``w_TK`` is
    the KL's weight (``p_TK`` if mass-weighted, else ``t_TK``)."""
    num_tokens, num_slots = logits_TK.shape
    grad_TK = torch.empty_like(logits_TK)
    args = (
        logits_TK,
        slot_valid_TK,
        w_TK,
        max_T,
        log_sum_T,
        grad.contiguous(),
        grad_TK,
    )
    if num_slots <= 1024:
        _backward_kernel[(num_tokens,)](
            *args, 1, K=num_slots, CHUNK=256, num_warps=1, **_OPTIONS
        )
    else:
        _backward_2048_kernel[(num_tokens,)](*args, num_warps=8, **_OPTIONS)
    return grad_TK
