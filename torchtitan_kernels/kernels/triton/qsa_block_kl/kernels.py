# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``qsa_block_kl`` that match its native reference bit
for bit on the validated environment below.

Native (eager) sets unused slots (score -inf) to the fp32 minimum and runs
log_softmax over each row of B slots (ATen's SoftMax.cu); it zeroes the
teacher there, sums each row with ATen's generic reduction (Reduce.cuh),
divides by that sum clamped at 1e-30, forms ``xlogy(t, t) - t * log_q`` per
slot and sums it over every slot with ATen's sum. Its backward is ``-g * t``
through log_softmax's backward, zeroed in unused slots. The kernels
reproduce its orders:

- log_softmax's sum and its backward's row sum ``S``: lane l of a warp adds
  slots l, l + 32, l + 64, ... in order (from +0); the 32 lanes combine by a
  butterfly (offsets 16, 8, .., 1), a halving tree. ``log_q = (x - max) -
  log(sum)``.
- The teacher's row sum: ``bw`` lanes (``bh`` = the largest power of 2 up to
  min(T, 16), ``bw = min(B / 4, 512 / bh)``, as the generic reduction picks
  them), lane x keeping 4 accumulators (one per element of a 4-vector) over
  the vectors x, x + bw, ... in order; each lane chains its 4 accumulators,
  then the lanes combine by a halving tree. From 16 rows up, ``bw = 32``.
- The sum over all N = T B slots (ATen's sum of a contiguous fp32 vector,
  N >= 2048): ``full_sum_ctas(N)`` CTAs of 512 threads; thread x of CTA z adds
  element e of the 16-byte vectors ``z * 512 + x + k * 512 * ctas`` into its
  accumulator e (from +0), chains its 4 accumulators, the CTA's threads
  combine by a halving tree, and the last CTA to finish adds the CTAs' sums
  (thread x adds CTAs x, x + 512, x + 1024, .. in order, then a halving
  tree).
- The gradient is ``fma(-exp(log_q), S, -g * t)`` on used slots (native's
  multiply and subtraction contracted to one fma), 0 elsewhere.

The forward from 16 rows up (``_forward_kernel``) computes the slot values
where it sums them: CTA z's 2048-value blocks z, z + ctas, .. are
R = 2048 / B rows each, and program (z, r) - one warp, lane l holding slots
l, l + 32, .. of its row - visits row r of each, keeping the 512 slots'
accumulators; the last of a CTA's R programs to finish sums them in ATen's
order and the last CTA adds the CTAs' (ATen's semaphores). No ``[T, B]``
buffer is written. With fewer rows (another teacher-sum order) or more than
2^29 slots, ``_row_forward_kernel`` writes each slot's value and ATen sums
them. The backward (``_backward_kernel``, one row per warp) reads adjacent
slot pairs (8-byte accesses): lane l's first B / 64 slots are component
l % 2 of thread l // 2, the rest of thread 16 + l // 2, and lane l's chain
passes from the first thread to the second.

Exact shortcuts (same bits as native's ops, fewer instructions):

- ``div_rn`` (IEEE division, as native's ``/``) takes a slow path for a zero
  dividend; ``_div`` divides 1 there instead and selects the signed zero.
- Rows whose nonzero teacher values and teacher sum lie in [2^-60, 2^60]
  (``_fast_row``; a sum of 1e-30 means every value is +0) divide by the
  correctly rounded reciprocal ``r = 1 / s`` with two corrections
  (``_div_fast``): q1 is within an ulp of a / s and Markstein's theorem makes
  ``q1 + r (a - s q1)`` the correctly rounded quotient; nothing over- or
  underflows in that range. Their logs (of quotients in [2^-120, 1]) run
  libdevice's ``logf`` without its denormal, inf/NaN and negative handling
  (``_log_fast``). The forward saves ``r`` (0 for other rows) for the
  backward. Checked against ``div_rn`` on 5e10 pairs and against ``logf`` on
  every positive normal float.

A row's max doesn't change the bits: it is exact without NaNs, and a NaN
score makes the row's sum, so every log-prob, NaN. Native's xlogy gives a NaN
of another payload, but every NaN becomes the canonical one in the sum.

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

from torchtitan_kernels.kernels.triton.mse_loss.kernels import full_sum_ctas

# B values native's kernels run in the orders above.
NUM_BLOCKS = (256, 512, 1024)

_NEG_INF = tl.constexpr(float("-inf"))
_FP32_LOWEST = tl.constexpr(-3.4028234663852886e38)
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

# The fused forward's range: the teacher sum's 32-lane order from 16 rows
# up, ATen's sum of N >= 2048 values in 32-bit indexing.
_FUSED_MIN_TOKENS = 16
_FUSED_MAX_VALUES = 2**29
_BLOCK = tl.constexpr(2048)  # values a sum CTA's 512 threads add per step
_STATS = tl.constexpr(4)  # per row: max, log(sum), clamped teacher sum, 1 / sum or 0

# _fast_row's range: bit patterns of 2^60 and 2^-60, and the values.
_HI_BITS = tl.constexpr(0x5D800000)
_LO_BITS_M1 = tl.constexpr(0x21800000 - 1)
_TWO_60 = tl.constexpr(1.152921504606847e18)
_TWO_M60 = tl.constexpr(8.673617379884035e-19)


def _teacher_sum_lanes(num_tokens: int, num_blocks: int) -> int:
    """``bw``: the lanes per row ATen's generic reduction (Reduce.cuh) gives
    the teacher's row sum over contiguous fp32 ``[T, B]`` rows, B in
    NUM_BLOCKS."""
    bh = min(1 << (num_tokens.bit_length() - 1), 16)
    return min(num_blocks // 4, 512 // bh)


@triton.jit
def _div(a, s):
    """``a / s`` correctly rounded (``div_rn``) for s > 0 or NaN. A zero
    dividend divides 1 instead (``div_rn``'s slow path is for zero
    dividends); 0 / s is a's signed zero, or NaN for a NaN s."""
    zero = a == 0
    q = tl.div_rn(tl.where(zero, 1.0, a), s)
    return tl.where(zero, tl.where(s != s, s, a), q)


@triton.jit
def _div_fast(a, s, r):
    """``a / s`` correctly rounded, given ``r = 1 / s`` correctly rounded,
    for a = +0 or 2^-60 <= a <= 2^60 and 2^-60 <= s <= 2^60: two corrections
    of ``a r``, the last exact by Markstein's theorem."""
    q = a * r
    q = tl.fma(tl.fma(-s, q, a), r, q)
    return tl.fma(tl.fma(-s, q, a), r, q)


@triton.jit
def _log_fast(t):
    """libdevice's ``logf`` (``__nv_logf``) for normal positive finite t: its
    operations without the denormal, inf/NaN and negative handling."""
    b = t.to(tl.int32, bitcast=True)
    e = (b - 0x3F2AAAAB) & -8388608  # 0xff800000
    f = (b - e).to(tl.float32, bitcast=True) - 1.0
    p = tl.fma(f, -0.13018856942653656, 0.14084610342979431152)
    p = tl.fma(f, p, -0.12148627638816833496)
    p = tl.fma(f, p, 0.13980610668659210205)
    p = tl.fma(f, p, -0.16684235632419586182)
    p = tl.fma(f, p, 0.20012299716472625732)
    p = tl.fma(f, p, -0.24999669194221496582)
    p = tl.fma(f, p, 0.33333182334899902344)
    p = tl.fma(f, p, -0.5)
    p = tl.fma(f, f * p, f)
    return tl.fma(e.to(tl.float32) * 1.1920928955078125e-07, 0.69314718246459960938, p)


@triton.jit
def _fast_row(t, teacher_sum):
    """Whether ``_div_fast`` and ``_log_fast`` hold for a row: every masked
    teacher value +0 or in [2^-60, 2^60] (no -0, negative, inf or NaN), and
    the sum in [2^-60, 2^60] or 1e-30 (then every value is +0)."""
    u = t.to(tl.uint32, bitcast=True)
    # each lane's slots first (in registers), then the lanes
    hi = tl.max(tl.max(u, axis=0), axis=0)
    lo = tl.min(tl.min(u - 1, axis=0), axis=0)
    sum_ok = ((teacher_sum >= _TWO_M60) & (teacher_sum <= _TWO_60)) | (
        teacher_sum == 1e-30
    )
    return (hi <= _HI_BITS) & (lo >= _LO_BITS_M1) & sum_ok


@triton.jit
def _xlogy(x, y):
    """torch.xlogy: 0 where x == 0 (unless y is NaN)."""
    r = tl.where(x == 0, 0.0, x * libdevice.log(y))
    return tl.where(y != y, float("nan"), r)


@triton.jit
def _halve(v, R: tl.constexpr, L: tl.constexpr):
    """[R, L] -> [R]: a halving tree, ``v[l] + v[l + L / 2]`` for l < L / 2,
    then L / 4, .., 1 (L a power of 2 up to 512). Each step adds pairs, so
    the layout doesn't change the order."""
    if L >= 512:
        v = tl.sum(tl.reshape(v, [R, 2, 256]), axis=1)
    if L >= 256:
        v = tl.sum(tl.reshape(v, [R, 2, 128]), axis=1)
    if L >= 128:
        v = tl.sum(tl.reshape(v, [R, 2, 64]), axis=1)
    if L >= 64:
        v = tl.sum(tl.reshape(v, [R, 2, 32]), axis=1)
    if L >= 32:
        v = tl.sum(tl.reshape(v, [R, 2, 16]), axis=1)
    if L >= 16:
        v = tl.sum(tl.reshape(v, [R, 2, 8]), axis=1)
    if L >= 8:
        v = tl.sum(tl.reshape(v, [R, 2, 4]), axis=1)
    if L >= 4:
        v = tl.sum(tl.reshape(v, [R, 2, 2]), axis=1)
    if L >= 2:
        v = tl.sum(tl.reshape(v, [R, 2, 1]), axis=1)
    return tl.reshape(v, [R])


@triton.jit
def _chain4(v, S0: tl.constexpr, S1: tl.constexpr):
    """[S0, S1, 4] -> [S0, S1]: ``((v0 + v1) + v2) + v3`` along the last dim."""
    e0, e1 = tl.split(tl.reshape(v, [S0, S1, 2, 2]))
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    return ((a0 + a1) + a2) + a3


@triton.jit
def _lane_offsets(one, NUM_ITERS: tl.constexpr):
    """[NUM_ITERS, 32] offsets 32 i + l. The runtime stride ``one`` (= 1)
    keeps Triton from vectorizing the lane axis, so lane l holds its slots
    in registers, in order."""
    return tl.arange(0, NUM_ITERS)[:, None] * 32 + tl.arange(0, 32)[None, :] * one


@triton.jit
def _lane_sum(v, NUM_ITERS: tl.constexpr):
    """Each lane's slots in order (a sequential in-thread cumsum; the +0 of
    the where is native's starting +0), then a butterfly over the 32
    lanes."""
    cumsum = tl.cumsum(v, axis=0)
    last = tl.arange(0, NUM_ITERS)[:, None] == NUM_ITERS - 1
    return tl.sum(tl.sum(tl.where(last, cumsum, 0.0), axis=0), axis=0)


@triton.jit(do_not_specialize=["one"])
def _forward_kernel(
    SCORES,
    TEACHER,
    STATS,
    PARTS,
    PART,
    LOSS,
    SEMAPHORES,
    num_tokens,
    num_sum_blocks,
    ctas,
    one,
    B: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    """Program (z, r), one warp: row r of sum CTA z's blocks z, z + ctas, ..
    (from 16 rows up: the teacher sum's lanes are 32)."""
    R: tl.constexpr = _BLOCK // B
    NUM_ITERS: tl.constexpr = B // 32
    z = tl.program_id(0) // R
    r = tl.program_id(0) % R
    # Lane l's slots: a [1, 32] base plus constant offsets 32 i, so the
    # loads take immediate offsets (see _lane_offsets for ``one``).
    lane = r * B + tl.arange(0, 32)[None, :] * one
    iters = tl.arange(0, NUM_ITERS)[:, None] * 32
    # The teacher sum's accumulator e of lane x (of 32) chains slots
    # 128 k + 4 x + e over k: with x = 8 g + l // 4 and e = l % 4, slot
    # 32 (4 k + g) + l, this warp's lane l's k-th slot of group g.
    last_k = tl.arange(0, B // 128)[:, None, None] == B // 128 - 1
    acc = tl.zeros([NUM_ITERS, 32], tl.float32)
    if PREFETCH:
        base = z.to(tl.int64) * _BLOCK + lane
        first = z * R + r < num_tokens
        next_x = tl.load((SCORES + base) + iters, mask=first, other=0.0)
        next_t = tl.load((TEACHER + base) + iters, mask=first, other=0.0)
    for block in range(z, num_sum_blocks, ctas):
        row = block * R + r
        if PREFETCH:
            # The next block's row loads while this one computes.
            x = next_x
            t = next_t
            base = (block + ctas).to(tl.int64) * _BLOCK + lane
            following = (block + ctas) * R + r < num_tokens
            next_x = tl.load((SCORES + base) + iters, mask=following, other=0.0)
            next_t = tl.load((TEACHER + base) + iters, mask=following, other=0.0)
        else:
            base = block.to(tl.int64) * _BLOCK + lane
            x = tl.load((SCORES + base) + iters, mask=row < num_tokens, other=0.0)
            t = tl.load((TEACHER + base) + iters, mask=row < num_tokens, other=0.0)
        if row < num_tokens:
            used = x != _NEG_INF
            x = tl.maximum(x, _FP32_LOWEST, propagate_nan=tl.PropagateNan.ALL)
            mx = tl.max(tl.max(x, axis=0), axis=0)
            x = x - mx
            log_sum = libdevice.log(_lane_sum(libdevice.exp(x), NUM_ITERS))
            t = t * used.to(tl.float32)
            cumsum = tl.cumsum(tl.reshape(t, [B // 128, 4, 32]), axis=0)
            lane_acc = tl.sum(tl.where(last_k, cumsum, 0.0), axis=0)  # [g, l]
            teacher_sum = _chain4(
                tl.reshape(lane_acc, [4, 8, 4]), 4, 8
            )  # lane 8 g + l // 4
            teacher_sum = tl.sum(
                _halve(tl.reshape(teacher_sum, [1, 32]), 1, 32), axis=0
            )
            # clamp_min(1e-30), which keeps a NaN.
            teacher_sum = tl.where(
                teacher_sum != teacher_sum, teacher_sum, tl.maximum(teacher_sum, 1e-30)
            )
            fast = _fast_row(t, teacher_sum)
            inv = tl.div_rn(1.0, teacher_sum)
            if fast:
                t = _div_fast(t, teacher_sum, inv)
                log_t = _log_fast(t)
            else:
                t = _div(t, teacher_sum)
                log_t = libdevice.log(t)
            # xlogy(t, t) - t * log_q
            acc += tl.where(t == 0, 0.0, t * log_t) - t * (x - log_sum)
            tl.store(STATS + row * _STATS, mx)
            tl.store(STATS + row * _STATS + 1, log_sum)
            tl.store(STATS + row * _STATS + 2, teacher_sum)
            tl.store(STATS + row * _STATS + 3, tl.where(fast, inv, 0.0))
    tl.store((PARTS + z.to(tl.int64) * _BLOCK + lane) + iters, acc)
    # The last of the CTA's R programs sums its slots: thread x's
    # accumulators are values 4 x .. 4 x + 3 of the block.
    tl.debug_barrier()
    if tl.atomic_add(SEMAPHORES + z, 1, sem="acq_rel") == R - 1:
        tl.store(SEMAPHORES + z, 0)
        v = tl.load(
            PARTS + z.to(tl.int64) * _BLOCK + tl.arange(0, _BLOCK), cache_modifier=".cg"
        )
        cta_sum = _halve(_chain4(tl.reshape(v, [1, 512, 4]), 1, 512), 1, 512)
        if ctas == 1:
            tl.store(LOSS + tl.arange(0, 1), cta_sum)
        else:
            tl.store(PART + z + tl.arange(0, 1), cta_sum)
            # The last CTA adds the CTAs' sums: thread x adds CTAs x, x + 512,
            # x + 1024, .. in order. Its first add, +0 + CTA x, is CTA x's sum.
            tl.debug_barrier()
            if tl.atomic_add(SEMAPHORES + ctas, 1, sem="acq_rel") == ctas - 1:
                tl.store(SEMAPHORES + ctas, 0)
                x = tl.arange(0, 512)
                s = tl.load(PART + x, mask=x < ctas, other=0.0, cache_modifier=".cg")
                for c in range(512, ctas, 512):
                    s += tl.load(
                        PART + c + x, mask=c + x < ctas, other=0.0, cache_modifier=".cg"
                    )
                tl.store(
                    LOSS + tl.arange(0, 1), _halve(tl.reshape(s, [1, 512]), 1, 512)
                )


@triton.jit(do_not_specialize=["one"])
def _row_forward_kernel(
    SCORES,
    TEACHER,
    OUT,
    STATS,
    one,
    B: tl.constexpr,
    BW: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """One row per program (one warp), for the rows ``_forward_kernel``
    leaves: each slot's value to ``OUT``, which ATen sums."""
    row = tl.program_id(0).to(tl.int64)
    base = row * B
    NUM_ITERS: tl.constexpr = B // 32
    offs = tl.arange(0, CHUNK)
    m = tl.full([CHUNK], _NEG_INF, tl.float32)
    for c in tl.static_range(0, B, CHUNK):
        x = tl.load(SCORES + base + c + offs)
        m = tl.maximum(m, tl.where(x != _NEG_INF, x, _FP32_LOWEST))
    mx = tl.max(m, axis=0)
    x = tl.load(SCORES + base + _lane_offsets(one, NUM_ITERS))
    x = tl.where(x != _NEG_INF, x, _FP32_LOWEST)
    log_sum = libdevice.log(_lane_sum(libdevice.exp(x - mx), NUM_ITERS))
    offs4 = tl.arange(0, 4 * BW)
    acc = tl.zeros([4 * BW], tl.float32)
    for c in tl.static_range(0, B, 4 * BW):
        used = tl.load(SCORES + base + c + offs4) != _NEG_INF
        acc = acc + tl.load(TEACHER + base + c + offs4) * used.to(tl.float32)
    lane_acc = _chain4(tl.reshape(acc, [1, BW, 4]), 1, BW)
    teacher_sum = tl.sum(_halve(lane_acc, 1, BW), axis=0)
    teacher_sum = tl.where(
        teacher_sum != teacher_sum, teacher_sum, tl.maximum(teacher_sum, 1e-30)
    )
    for c in tl.static_range(0, B, CHUNK):
        x = tl.load(SCORES + base + c + offs)
        used = x != _NEG_INF
        log_q = (tl.where(used, x, _FP32_LOWEST) - mx) - log_sum
        t = _div(tl.load(TEACHER + base + c + offs) * used.to(tl.float32), teacher_sum)
        tl.store(OUT + base + c + offs, _xlogy(t, t) - t * log_q)
    tl.store(STATS + row * _STATS, mx)
    tl.store(STATS + row * _STATS + 1, log_sum)
    tl.store(STATS + row * _STATS + 2, teacher_sum)
    tl.store(STATS + row * _STATS + 3, 0.0)


@triton.jit
def _backward_kernel(SCORES, TEACHER, STATS, GRAD, GRAD_SCORES, B: tl.constexpr):
    """One row per program (one warp), 8-byte accesses: lane l's slots
    l + 32 i are component l % 2 of threads l // 2 (i < B / 64) and
    16 + l // 2 (the rest); its chain runs through the first's, then the
    second's."""
    NUM_HALF: tl.constexpr = B // 64
    row = tl.program_id(0)
    j = tl.arange(0, NUM_HALF)[:, None, None, None]
    half = tl.arange(0, 2)[None, :, None, None]
    offs = (
        j * 32
        + half * (NUM_HALF * 32)
        + tl.arange(0, 16)[None, None, :, None] * 2
        + tl.arange(0, 2)[None, None, None, :]
    )
    base = row.to(tl.int64) * B
    neg_grad = -tl.load(GRAD)
    mx = tl.load(STATS + row * _STATS)
    log_sum = tl.load(STATS + row * _STATS + 1)
    teacher_sum = tl.load(STATS + row * _STATS + 2)
    inv = tl.load(STATS + row * _STATS + 3)
    x = tl.load(SCORES + base + offs, eviction_policy="evict_first")
    t = tl.load(TEACHER + base + offs, eviction_policy="evict_first")
    # 1.0 where x != -inf. Opaque to the compiler, so the where at the end
    # tests x again rather than holding a predicate per slot.
    used = tl.inline_asm_elementwise(
        "set.neu.f32.f32 $0, $1, 0fFF800000;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    t = t * used
    if inv > 0:
        g_slot = neg_grad * _div_fast(t, teacher_sum, inv)
    else:
        g_slot = neg_grad * _div(t, teacher_sum)
    # Lane l's chain from +0 (native's start): its first thread's slots in
    # order (an in-thread cumsum), then its second thread's, continuing from
    # the first's total. The -0 fill takes one value exactly.
    last = j == NUM_HALF - 1
    chain = tl.zeros([16, 2], tl.float32)
    for h in tl.static_range(2):
        start = (j == 0) & (half == h)
        cumsum = tl.cumsum(
            tl.where(start, g_slot + chain[None, None, :, :], g_slot), axis=0
        )
        chain = tl.sum(
            tl.sum(tl.where(last & (half == h), cumsum, -0.0), axis=0), axis=0
        )
    row_sum = tl.sum(_halve(tl.reshape(chain, [1, 32]), 1, 32), axis=0)
    log_q = (
        tl.maximum(x, _FP32_LOWEST, propagate_nan=tl.PropagateNan.ALL) - mx
    ) - log_sum
    grad = tl.where(x != _NEG_INF, tl.fma(-libdevice.exp(log_q), row_sum, g_slot), 0.0)
    tl.store(GRAD_SCORES + base + offs, grad)


def covers(scores_QB, teacher_QB) -> bool:
    """Whether these kernels take the inputs: contiguous fp32 scores and
    teacher, both [Q, B] with Q >= 1 and B in NUM_BLOCKS."""
    return (
        scores_QB.dim() == 2
        and teacher_QB.shape == scores_QB.shape
        and scores_QB.dtype == torch.float32
        and teacher_QB.dtype == torch.float32
        and scores_QB.shape[1] in NUM_BLOCKS
        and scores_QB.shape[0] >= 1
        and scores_QB.is_contiguous()
        and teacher_QB.is_contiguous()
    )


_SEMAPHORES: dict[tuple[torch.device, int], torch.Tensor] = {}


def _semaphores(device: torch.device) -> torch.Tensor:
    """The fused forward's counters, zero between launches (the kernel resets
    them): one per sum CTA plus the last CTA's, for the most CTAs a fused
    launch takes (``_FUSED_MAX_VALUES`` slots). One buffer per device and
    stream, as launches on one stream don't overlap; a zeroed buffer per
    launch would cost a memset, 2 us at 4k tokens. A CUDA graph captured
    before its stream has one zeroes its own at each replay."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _SEMAPHORES:
        size = full_sum_ctas(_FUSED_MAX_VALUES, device) + 1
        counters = torch.zeros(size, device=device, dtype=torch.int32)
        if torch.cuda.is_current_stream_capturing():
            return counters
        _SEMAPHORES[key] = counters
    return _SEMAPHORES[key]


def forward(scores_QB, teacher_QB):
    """``(loss, stats_Q4)``: the summed KL, then each row's log_softmax max
    and log-sum, clamped teacher sum and the reciprocal ``backward`` divides
    by (0 for rows it divides by the sum), which ``backward`` takes."""
    num_tokens, num_blocks = scores_QB.shape
    n = num_tokens * num_blocks
    f32 = dict(device=scores_QB.device, dtype=torch.float32)
    stats_Q4 = torch.empty(num_tokens, _STATS.value, **f32)
    if num_tokens < _FUSED_MIN_TOKENS or n > _FUSED_MAX_VALUES:
        out_QB = torch.empty_like(scores_QB)
        _row_forward_kernel[(num_tokens,)](
            scores_QB,
            teacher_QB,
            out_QB,
            stats_Q4,
            1,
            B=num_blocks,
            BW=_teacher_sum_lanes(num_tokens, num_blocks),
            # Launch shape only: tuned on GB300.
            CHUNK=256,
            num_warps=1,
            **_OPTIONS,
        )
        # The same ATen sum over every slot as native's.
        return out_QB.sum(), stats_Q4
    ctas = full_sum_ctas(n, scores_QB.device)
    semaphores = _semaphores(scores_QB.device)
    assert ctas < semaphores.numel(), (ctas, semaphores.numel())
    loss = torch.empty((), **f32)
    parts = torch.empty(ctas * _BLOCK.value, **f32)
    part = torch.empty(ctas, **f32)
    # Launch shape only (tuned on GB300): prefetching a row holds 32 more
    # registers; 128 per thread keeps a CTA's programs resident at once.
    prefetch = num_blocks <= 512
    _forward_kernel[(ctas * (_BLOCK.value // num_blocks),)](
        scores_QB,
        teacher_QB,
        stats_Q4,
        parts,
        part,
        loss,
        semaphores,
        num_tokens,
        triton.cdiv(n, _BLOCK.value),
        ctas,
        1,
        B=num_blocks,
        PREFETCH=prefetch,
        num_warps=1,
        **_OPTIONS,
        **({"maxnreg": 128} if prefetch else {}),
    )
    return loss, stats_Q4


def backward(grad, scores_QB, teacher_QB, stats_Q4):
    """``scores_QB``'s gradient for the loss's gradient ``grad``."""
    num_tokens, num_blocks = scores_QB.shape
    grad_QB = torch.empty_like(scores_QB)
    _backward_kernel[(num_tokens,)](
        scores_QB,
        teacher_QB,
        stats_Q4,
        grad.contiguous(),
        grad_QB,
        B=num_blocks,
        num_warps=1,
        **_OPTIONS,
    )
    return grad_QB
