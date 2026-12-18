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
through log_softmax's backward, zeroed in unused slots. These kernels write
the same per-slot values in one pass per row, and the custom op sums them
with the same ATen call, so the loss sums in native's order at every T. They
reproduce the row sums:

- log_softmax's sum and its backward's row sum ``S``: lane l of a warp adds
  slots l, l + 32, l + 64, ... in order; the 32 lanes combine by a butterfly
  (offsets 16, 8, .., 1), a halving tree. ``log_q = (x - max) - log(sum)``.
- The teacher's row sum: ``bw`` lanes (``bh`` = the largest power of 2 up to
  min(T, 16), ``bw = min(B / 4, 512 / bh)``, as the generic reduction picks
  them), lane x keeping 4 accumulators (one per element of a 4-vector) over
  the vectors x, x + bw, ... in order; each lane chains its 4 accumulators,
  then the lanes combine by a halving tree.
- The gradient is ``fma(-exp(log_q), S, -g * t)`` on used slots (native's
  multiply and subtraction contracted to one fma), 0 elsewhere.

A row's max doesn't change the bits: it is exact without NaNs, and a NaN
score makes the row's sum, so every log-prob, NaN.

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

# B values native's kernels run in the orders above.
NUM_BLOCKS = (256, 512, 1024)

_NEG_INF = tl.constexpr(float("-inf"))
_FP32_LOWEST = tl.constexpr(-3.4028234663852886e38)
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


def _teacher_sum_lanes(num_tokens: int, num_blocks: int) -> int:
    """``bw``: the lanes per row ATen's generic reduction (Reduce.cuh) gives
    the teacher's row sum over contiguous fp32 ``[T, B]`` rows, B in
    NUM_BLOCKS."""
    bh = min(1 << (num_tokens.bit_length() - 1), 16)
    return min(num_blocks // 4, 512 // bh)


@triton.jit
def _xlogy(x, y):
    """torch.xlogy: 0 where x == 0 (unless y is NaN)."""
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
def _chain4(v, LANES: tl.constexpr):
    """[4 LANES] -> [LANES]: ((v[4 t] + v[4 t + 1]) + v[4 t + 2]) + v[4 t + 3]."""
    e = tl.reshape(v, [LANES, 2, 2])
    e0, e1 = tl.split(e)
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    return ((a0 + a1) + a2) + a3


@triton.jit(do_not_specialize=["one"])
def _forward_kernel(
    SCORES,
    TEACHER,
    OUT,
    MAX,
    LOG_SUM,
    TEACHER_SUM,
    one,
    B: tl.constexpr,
    BW: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """One row per program (one warp)."""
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
    lane_sums = tl.sum(tl.reshape(_chain4(acc, BW), [BW // 32, 32]), axis=0)
    teacher_sum = tl.sum(lane_sums, axis=0)
    # clamp_min(1e-30), which keeps a NaN.
    teacher_sum = tl.where(
        teacher_sum != teacher_sum, teacher_sum, tl.maximum(teacher_sum, 1e-30)
    )
    for c in tl.static_range(0, B, CHUNK):
        x = tl.load(SCORES + base + c + offs)
        used = x != _NEG_INF
        log_q = (tl.where(used, x, _FP32_LOWEST) - mx) - log_sum
        t = tl.load(TEACHER + base + c + offs) * used.to(tl.float32)
        t = tl.div_rn(t, teacher_sum)
        tl.store(OUT + base + c + offs, _xlogy(t, t) - t * log_q)
    tl.store(MAX + row, mx)
    tl.store(LOG_SUM + row, log_sum)
    tl.store(TEACHER_SUM + row, teacher_sum)


@triton.jit(do_not_specialize=["one"])
def _backward_kernel(
    SCORES,
    TEACHER,
    MAX,
    LOG_SUM,
    TEACHER_SUM,
    GRAD,
    GRAD_SCORES,
    one,
    B: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """One row per program (one warp)."""
    row = tl.program_id(0).to(tl.int64)
    base = row * B
    NUM_ITERS: tl.constexpr = B // 32
    neg_grad = -tl.load(GRAD)
    mx = tl.load(MAX + row)
    log_sum = tl.load(LOG_SUM + row)
    teacher_sum = tl.load(TEACHER_SUM + row)
    lanes = _lane_offsets(one, NUM_ITERS)
    used = (tl.load(SCORES + base + lanes) != _NEG_INF).to(tl.float32)
    t = tl.div_rn(tl.load(TEACHER + base + lanes) * used, teacher_sum)
    row_sum = _lane_sum(neg_grad * t, NUM_ITERS)
    offs = tl.arange(0, CHUNK)
    for c in tl.static_range(0, B, CHUNK):
        x = tl.load(SCORES + base + c + offs)
        used = x != _NEG_INF
        t = tl.load(TEACHER + base + c + offs) * used.to(tl.float32)
        g_slot = neg_grad * tl.div_rn(t, teacher_sum)
        log_q = (tl.where(used, x, _FP32_LOWEST) - mx) - log_sum
        grad = tl.where(used, tl.fma(-libdevice.exp(log_q), row_sum, g_slot), 0.0)
        tl.store(GRAD_SCORES + base + c + offs, grad)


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


def forward(scores_QB, teacher_QB):
    """``(loss, max_Q, log_sum_Q, teacher_sum_Q)``: the summed KL, then each
    row's log_softmax max and log-sum and clamped teacher sum, which
    ``backward`` takes."""
    num_tokens, num_blocks = scores_QB.shape
    out_QB = torch.empty_like(scores_QB)
    f32 = dict(device=scores_QB.device, dtype=torch.float32)
    max_Q, log_sum_Q, teacher_sum_Q = (torch.empty(num_tokens, **f32) for _ in range(3))
    _forward_kernel[(num_tokens,)](
        scores_QB,
        teacher_QB,
        out_QB,
        max_Q,
        log_sum_Q,
        teacher_sum_Q,
        1,
        B=num_blocks,
        BW=_teacher_sum_lanes(num_tokens, num_blocks),
        # Launch shape only: tuned on GB300.
        CHUNK=256,
        num_warps=1,
        **_OPTIONS,
    )
    # The same ATen sum over every slot as native's.
    return out_QB.sum(), max_Q, log_sum_Q, teacher_sum_Q


def backward(grad, scores_QB, teacher_QB, max_Q, log_sum_Q, teacher_sum_Q):
    """``scores_QB``'s gradient for the loss's gradient ``grad``."""
    num_tokens, num_blocks = scores_QB.shape
    grad_QB = torch.empty_like(scores_QB)
    _backward_kernel[(num_tokens,)](
        scores_QB,
        teacher_QB,
        max_Q,
        log_sum_Q,
        teacher_sum_Q,
        grad.contiguous(),
        grad_QB,
        1,
        B=num_blocks,
        CHUNK=256,
        num_warps=1,
        **_OPTIONS,
    )
    return grad_QB
