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
  T * K slots (Reduce.cuh), without writing them out. ATen's launch for n
  contiguous fp32 values, from n and the GPU: CTAs of BW threads (BW = 512,
  or the largest power of two <= n / 4 when smaller), ``CTAS`` of them
  (``_sum_launch``). Chunk g holds slots [4 BW g, 4 BW (g + 1)); thread t of
  CTA c keeps 4 accumulators that add slots 4 BW g + 4 t + e (e = 0..3) of
  chunks g = c, c + CTAS, .. in order, then combines them
  ``((a0 + a1) + a2) + a3``; a halving tree over the BW threads gives the
  CTA's sum. Over the CTAs, thread t of the last CTA to finish (an atomic
  ticket picks it, as in ATen) adds the sums of CTAs t, t + BW, .. in order
  and a halving tree over the BW threads gives the loss.
  A chunk holds whole rows (4 BW is a multiple of K), so one program per
  CTA reads each row's max and log-sum once per chunk. Past 2^29 slots,
  native's sum splits for 32-bit indexing: the kernels write the terms and
  run native's sum on them.
- Backward, the row sum ``S`` of log_softmax's output gradient: for
  K <= 1024 in the forward's lane order; for K = 2048, 256 lanes, lane t
  adds the elements of its 4-vectors t and t + 256 in order, then a halving
  tree within each warp and over the 8 warps. The gradient is
  ``fma(-exp(log_q), S, g_slot)`` on valid slots (native's multiply and
  subtraction contracted to one fma), 0 elsewhere.

A row's max doesn't change the bits: it is exact without NaNs, and a NaN
logit in a valid slot makes the row's sum, so every log-prob, NaN. A row
with no valid slot gets a NaN log-sum, which nothing reads: all its terms
and gradients are masked to 0.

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
def _lane_offsets(one, NUM_ITERS: tl.constexpr):
    """[NUM_ITERS, 32] offsets 32 i + l. The runtime stride ``one`` (= 1)
    keeps Triton from vectorizing the lane axis, so lane l holds its slots
    in registers, in order."""
    return tl.arange(0, NUM_ITERS)[:, None] * 32 + tl.arange(0, 32)[None, :] * one


@triton.jit
def _lane_sum(v, NUM_ITERS: tl.constexpr):
    """Each lane's slots in order (a sequential in-thread cumsum), then a
    butterfly over the 32 lanes."""
    cumsum = tl.cumsum(v, axis=0)
    last = tl.arange(0, NUM_ITERS)[:, None] == NUM_ITERS - 1
    return tl.sum(tl.sum(tl.where(last, cumsum, 0.0), axis=0), axis=0)


@triton.jit
def _add_vectors(acc, v, LANES: tl.constexpr):
    """acc[t] + v[4 t] + v[4 t + 1] + v[4 t + 2] + v[4 t + 3], in order."""
    e = tl.reshape(v, [LANES, 2, 2])
    e0, e1 = tl.split(e)
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    return (((acc + a0) + a1) + a2) + a3


@triton.jit(do_not_specialize=["one"])
def _row_stats_kernel(
    LOGITS, VALID, MAX, LOG_SUM, TICKETS, T, one, K: tl.constexpr, ROWS: tl.constexpr
):
    """ROWS rows per program, one per warp: each row's max and log-sum. Also
    zeroes the CTA sum kernel's ticket counter, which runs next."""
    NUM_ITERS: tl.constexpr = K // 32
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    row_ok = rows < T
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
    if pid == 0:
        tl.store(TICKETS, 0)


@triton.jit
def _terms(
    LOGITS,
    VALID,
    T_,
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
    for its R rows; MASKED for the last chunk, which can end past slot N."""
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
        t = tl.load(T_ + slots, mask=mask, other=0.0)
        if MASS_WEIGHTED:
            w = tl.load(W + slots, mask=mask, other=0.0)
    else:
        valid = tl.load(VALID + slots) != 0
        x = tl.load(LOGITS + slots)
        mx = tl.load(MAX + rows)
        log_sum = tl.load(LOG_SUM + rows)
        t = tl.load(T_ + slots)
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
def _halving_tree(v, N: tl.constexpr):
    """[N] -> scalar: v[t] + v[t + N / 2], then the same over N / 2, .., 1."""
    for n in tl.static_range(N.bit_length() - 2, -1, -1):
        v = tl.sum(tl.reshape(v, [2, 1 << n]), axis=0)
    return tl.reshape(v, [])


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
        acc += _terms(
            LOGITS, VALID, T_, W, MAX, LOG_SUM, g, N, K, R, MASS_WEIGHTED, False
        )
    # A partial last chunk is its CTA's last.
    if (N % (4 * BW) != 0) & (num_full % CTAS == c):
        acc += _terms(
            LOGITS, VALID, T_, W, MAX, LOG_SUM, num_full, N, K, R, MASS_WEIGHTED, True
        )
    # Thread t's accumulators 4 t + e, e = 0..3.
    a = tl.reshape(acc, [BW, 2, 2])
    e01, e23 = tl.split(tl.permute(a, (0, 2, 1)))
    a0, a1 = tl.split(e01)
    a2, a3 = tl.split(e23)
    cta_sum = _halving_tree(((a0 + a1) + a2) + a3, BW)
    if CTAS == 1:
        tl.store(LOSS, cta_sum)
    else:
        tl.store(CTA_SUM + c, cta_sum)
        tl.debug_barrier()
        # The ticket only picks which CTA adds; the order is by index: thread
        # t adds the sums of CTAs t, t + BW, .. in order, then a halving tree.
        if tl.atomic_add(TICKETS, 1, sem="acq_rel", scope="gpu") == CTAS - 1:
            t = tl.arange(0, BW)
            v = tl.zeros([BW], tl.float32)
            for k in tl.range(0, CTAS, BW):
                v = v + tl.load(
                    CTA_SUM + k + t, mask=k + t < CTAS, other=0.0, cache_modifier=".cg"
                )
            tl.store(LOSS, _halving_tree(v, BW))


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
    terms = _terms(LOGITS, VALID, T_, W, MAX, LOG_SUM, g, N, K, R, MASS_WEIGHTED, True)
    rr = tl.arange(0, R)
    slots = g * 2048 + rr[:, None] * K + tl.arange(0, K)[None, :]
    tl.store(OUT + slots, terms, mask=slots < N)


@triton.jit
def _slot_grad(LOGITS, VALID, W, base, offs, any_valid, mx, log_sum, neg_grad):
    """``(g_slot, log_q, valid)`` at ``offs``: log_softmax's output gradient
    and output."""
    valid = tl.load(VALID + base + offs) != 0
    x = tl.where(valid, tl.load(LOGITS + base + offs), _NEG_INF)
    x = tl.where(any_valid, x, 0.0)
    w = tl.load(W + base + offs)
    return tl.where(valid, neg_grad * w, 0.0), (x - mx) - log_sum, valid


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
    lanes = _lane_offsets(one, NUM_ITERS)
    valid = tl.load(VALID + base + lanes) != 0
    row_sum = _lane_sum(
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
def _backward_2048_kernel(LOGITS, VALID, W, MAX, LOG_SUM, GRAD, GRAD_LOGITS):
    """K = 2048, one row per program (8 warps: 256 lanes)."""
    row = tl.program_id(0).to(tl.int64)
    base = row * 2048
    neg_grad = -tl.load(GRAD)
    offs = tl.arange(0, 2048)
    any_valid = tl.max((tl.load(VALID + base + offs) != 0).to(tl.int32), axis=0) != 0
    mx = tl.load(MAX + row)
    log_sum = tl.load(LOG_SUM + row)
    offs4 = tl.arange(0, 1024)
    acc = tl.zeros([256], tl.float32)
    for c in tl.static_range(0, 2048, 1024):
        g_slot, _, _ = _slot_grad(
            LOGITS, VALID, W, base, c + offs4, any_valid, mx, log_sum, neg_grad
        )
        acc = _add_vectors(acc, g_slot, 256)
    row_sum = tl.sum(acc, axis=0)
    g_slot, log_q, valid = _slot_grad(
        LOGITS, VALID, W, base, offs, any_valid, mx, log_sum, neg_grad
    )
    grad = tl.where(valid, tl.fma(-libdevice.exp(log_q), row_sum, g_slot), 0.0)
    tl.store(GRAD_LOGITS + base + offs, grad)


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


# ATen's sum takes 32-bit indexing up to 2^31 bytes; past that it splits.
_MAX_FUSED_SLOTS = 2**29

# Launch shapes only, tuned on GB300: rows per program of the row stats
# kernel, warps per program of the CTA sum kernel.
_STATS_ROWS = {512: 2, 1024: 1, 2048: 1}
_SUM_WARPS = {512: 8, 1024: 8, 2048: 16}


def _sum_launch(n: int, device: torch.device) -> tuple[int, int]:
    """``(BW, CTAS)``: threads per CTA and CTAs of ATen's sum over n
    contiguous fp32 values (Reduce.cuh's setReduceConfig, n <= 2^29)."""
    # Vectorized by 4; block width: the largest power of two <= n / 4, at
    # most 512; one row of threads.
    bw = min(512, 1 << ((n // 4).bit_length() - 1))
    values_per_thread = -(-n // bw)
    if values_per_thread < 256:
        return bw, 1
    props = torch.cuda.get_device_properties(device)
    target = props.multi_processor_count * (props.max_threads_per_multi_processor // bw)
    # std::clamp(target, values / 256, values / 16), rounded up.
    ctas = min(max(target, -(-values_per_thread // 256)), -(-values_per_thread // 16))
    return bw, ctas


def forward(p_TK, t_TK, logits_TK, slot_valid_TK, *, mass_weighted: bool):
    """``(loss, max_T, log_sum_T)``: the summed KL, then each row's
    log_softmax max and log-sum, which ``backward`` takes."""
    num_tokens, num_slots = logits_TK.shape
    n = num_tokens * num_slots
    f32 = dict(device=logits_TK.device, dtype=torch.float32)
    max_T, log_sum_T = torch.empty(num_tokens, **f32), torch.empty(num_tokens, **f32)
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
    w_TK = p_TK if mass_weighted else t_TK
    if n > _MAX_FUSED_SLOTS:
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
    bw, ctas = _sum_launch(n, logits_TK.device)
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


def backward(
    grad, p_TK, t_TK, logits_TK, slot_valid_TK, max_T, log_sum_T, *, mass_weighted
):
    """``logits_TK``'s gradient for the loss's gradient ``grad``."""
    num_tokens, num_slots = logits_TK.shape
    grad_TK = torch.empty_like(logits_TK)
    args = (
        logits_TK,
        slot_valid_TK,
        p_TK if mass_weighted else t_TK,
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
