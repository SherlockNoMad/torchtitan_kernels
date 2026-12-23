# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``sparse_indexer_scores`` that match its native reference
bit for bit on the validated environment below.

Native (eager) rounds ``relu(logits) * idx_w`` to bf16 per element, sums it
over the heads with ATen's reduction (fp32 accumulators, one bf16 rounding)
and writes -inf in invalid slots. Its backward zeroes the tangent in invalid
slots, then rounds ``g * relu(logits)`` and ``g * idx_w`` to bf16 per element:
the first summed over the slots (ATen's reduction again) is the weights'
gradient, the second, zeroed where ``relu(logits) <= 0``, the logits'. These
kernels compute the same values and add in ATen's orders, which depend on H
and K (``Reduce.cuh``: ``setReduceConfig``, ``thread_reduce_impl``,
``block_y_reduce``):

- Forward, the sum over H (a strided dim, 4 outputs per thread):
  - H = 64: 4 warps y split the heads. Warp y adds heads y + 4 i + 16 n into
    accumulator i (n = 0, 1, .. in order), chains its accumulators
    ``((a0 + a1) + a2) + a3``, and the warps' sums fold as
    ``(y0 + y2) + (y1 + y3)``.
  - H = 32: one thread adds heads i + 4 n into accumulator i, then chains them.
- Backward, the sum over K (a contiguous bf16 row, one warp per row): lane l
  adds slots 8 l + e + 256 n into accumulator e (VEC 8), chains its 8
  accumulators in e order, and the 32 lanes fold as a halving tree (offsets
  16, 8, .., 1).

Every accumulator starts at +0.0, as ATen's do. Kernels are compiled without
fp contraction (``enable_fp_fusion=False``) and without flushing denormals
(``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Native's order is a property of torch's
kernels and the compiler they are built with; other torch builds or GPUs can
change it.
"""

import torch
import triton
import triton.language as tl

# (H, K) pairs native sums in the orders above: the models'. ATen's order
# over the heads depends on H and on K % 4, over the slots on K.
HEADS_SLOTS = ((64, 512), (64, 1024), (32, 2048))

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

# Backward (ROWS, GROUPS) per (H, K): GROUPS groups of ROWS heads per program,
# ROWS * GROUPS dividing H. Launch shape only: tuned on GB300.
_BACKWARD_LAUNCH = {(64, 512): (4, 2), (64, 1024): (2, 1), (32, 2048): (2, 1)}

# Forward (BLOCK, num_warps) at H = 32 up to a token count (RL decode and
# small prefills); more tokens take (256, 4).
_FORWARD_LAUNCH_H32 = ((32, (64, 4)), (128, (128, 4)))


def _forward_launch(num_tokens, num_heads):
    """The forward's (BLOCK, num_warps). Launch shape only: tuned on GB300.
    At H = 32 and few tokens, smaller blocks put more programs in flight (2
    or 4 slot-head products per thread and step instead of 8)."""
    if num_heads == 64:
        return 128, 8
    for max_tokens, launch in _FORWARD_LAUNCH_H32:
        if num_tokens <= max_tokens:
            return launch
    return 256, 4


@triton.jit
def _relu(x):
    """torch.relu: NaN stays NaN."""
    return tl.where(x < 0, 0.0, x)


@triton.jit
def _bf16(x):
    """x rounded to bf16, back in fp32: an eager bf16 op's result."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _chain_pairs(a):
    """[B, 2, 2] (p, q) -> [B]: ``((a00 + a01) + a10) + a11``, index i = 2 p + q
    in order."""
    q0, q1 = tl.split(a)
    i0, i2 = tl.split(q0)
    i1, i3 = tl.split(q1)
    return ((i0 + i1) + i2) + i3


@triton.jit
def _heads_sum(acc, NUM_ACC: tl.constexpr):
    """[B, NUM_ACC] accumulators -> [B], in ATen's order over the heads."""
    B: tl.constexpr = acc.shape[0]
    if NUM_ACC == 16:
        # Accumulator j = y + 4 i of warp y; j = 8 p + 4 q + 2 r + s, so
        # i = 2 p + q and y = 2 r + s.
        a = tl.reshape(acc, [B, 2, 2, 2, 2])
        s0, s1 = tl.split(a)
        y0, y2 = tl.split(s0)
        y1, y3 = tl.split(s1)
        return (_chain_pairs(y0) + _chain_pairs(y2)) + (
            _chain_pairs(y1) + _chain_pairs(y3)
        )
    else:
        # One thread's 4 accumulators, j = 2 p + s.
        a = tl.reshape(acc, [B, 2, 2])
        s0, s1 = tl.split(a)
        a0, a2 = tl.split(s0)
        a1, a3 = tl.split(s1)
        return ((a0 + a1) + a2) + a3


@triton.jit
def _slots_sum(acc):
    """[R, 256] accumulators -> [R], in ATen's order over a row: lane l's
    accumulators 8 l + e chained in e order, then a halving tree over the 32
    lanes."""
    R: tl.constexpr = acc.shape[0]
    a = tl.reshape(acc, [R, 32, 2, 2, 2])  # e = 4 p + 2 q + s
    s0, s1 = tl.split(a)
    s0q0, s0q1 = tl.split(s0)
    s1q0, s1q1 = tl.split(s1)
    e0, e4 = tl.split(s0q0)
    e2, e6 = tl.split(s0q1)
    e1, e5 = tl.split(s1q0)
    e3, e7 = tl.split(s1q1)
    v = ((((((e0 + e1) + e2) + e3) + e4) + e5) + e6) + e7
    # Lane l + n adds into lane l, n = 16, 8, .., 1: each step sums a size-2
    # axis, one addition.
    for n in tl.static_range(4, -1, -1):
        v = tl.sum(tl.reshape(v, [R, 2, 1 << n]), axis=1)
    return tl.reshape(v, [R])


@triton.jit
def _forward_kernel(
    LOGITS,
    IDX_W,
    VALID,
    SCORES,
    H: tl.constexpr,
    K: tl.constexpr,
    NUM_ACC: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKEN_MAJOR: tl.constexpr,
):
    """BLOCK slots of one token per program: program (t, b) of a 2D grid, or
    with TOKEN_MAJOR program t * (K / BLOCK) + b of a 1D grid (a token's
    blocks in consecutive programs). The mask is loaded before the heads'
    loop, with the logits, not after it."""
    if TOKEN_MAJOR:
        pid = tl.program_id(0).to(tl.int64)
        t = pid // (K // BLOCK)
        k = (pid % (K // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    else:
        t = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, NUM_ACC)
    valid = tl.load(VALID + t * K + k) != 0
    acc = tl.zeros([BLOCK, NUM_ACC], tl.float32)
    for h in tl.range(0, H, NUM_ACC):
        x = tl.load(LOGITS + t * (H * K) + (h + j)[None, :] * K + k[:, None])
        w = tl.load(IDX_W + t * H + h + j)
        acc += _bf16(_relu(x.to(tl.float32)) * w.to(tl.float32)[None, :])
    scores = _heads_sum(acc, NUM_ACC)
    out = tl.where(valid, scores, float("-inf"))
    tl.store(SCORES + t * K + k, out.to(tl.bfloat16))


@triton.jit
def _backward_kernel(
    LOGITS,
    IDX_W,
    VALID,
    GRAD,
    GRAD_LOGITS,
    GRAD_IDX_W,
    H: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
):
    """GROUPS groups of ROWS heads of one token per program, in one
    software-pipelined loop over (group, block of 512 slots) steps."""
    BLOCKS: tl.constexpr = K // 512
    c = tl.arange(0, 512)
    group0 = tl.program_id(0).to(tl.int64) * GROUPS
    acc = tl.zeros([ROWS, 256], tl.float32)
    for step in tl.range(0, GROUPS * BLOCKS, num_stages=3):
        row0 = (group0 + step // BLOCKS) * ROWS  # the group's first row, t * H + h
        t = row0 // H
        rows = row0 + tl.arange(0, ROWS)
        k = (step % BLOCKS) * 512
        valid = tl.load(VALID + t * K + k + c) != 0
        g = tl.where(valid, tl.load(GRAD + t * K + k + c).to(tl.float32), 0.0)[None, :]
        offs = rows[:, None] * K + k + c[None, :]
        relu = _relu(tl.load(LOGITS + offs).to(tl.float32))
        # Slots k + j and k + 256 + j add into accumulator j, in that order.
        prod = tl.reshape(_bf16(g * relu), [ROWS, 2, 256])
        lo, hi = tl.split(tl.permute(prod, (0, 2, 1)))
        acc = (acc + lo) + hi
        w = tl.load(IDX_W + rows).to(tl.float32)[:, None]
        grad = tl.where(relu <= 0, 0.0, g * w)
        tl.store(GRAD_LOGITS + offs, grad.to(tl.bfloat16))
        if step % BLOCKS == BLOCKS - 1:
            tl.store(GRAD_IDX_W + rows, _slots_sum(acc).to(tl.bfloat16))
            acc = tl.zeros([ROWS, 256], tl.float32)


def covers(logits_THK, idx_w_TH, valid_TK) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 logits
    ``[T, H, K]`` and weights ``[T, H]``, a contiguous bool mask ``[T, K]``,
    T >= 1 and (H, K) in HEADS_SLOTS."""
    if logits_THK.dim() != 3:
        return False
    num_tokens, num_heads, num_slots = logits_THK.shape
    return (
        idx_w_TH.shape == (num_tokens, num_heads)
        and valid_TK.shape == (num_tokens, num_slots)
        and (num_heads, num_slots) in HEADS_SLOTS
        and num_tokens >= 1
        and logits_THK.dtype == idx_w_TH.dtype == torch.bfloat16
        and valid_TK.dtype == torch.bool
        and all(x.is_contiguous() for x in (logits_THK, idx_w_TH, valid_TK))
    )


def forward(logits_THK, idx_w_TH, valid_TK):
    """The scores, ``[T, K]`` bf16."""
    num_tokens, num_heads, num_slots = logits_THK.shape
    scores_TK = logits_THK.new_empty(num_tokens, num_slots)
    block, num_warps = _forward_launch(num_tokens, num_heads)
    token_major = num_heads == 32
    blocks = num_slots // block
    _forward_kernel[(num_tokens * blocks,) if token_major else (num_tokens, blocks)](
        logits_THK,
        idx_w_TH,
        valid_TK,
        scores_TK,
        H=num_heads,
        K=num_slots,
        NUM_ACC=16 if num_heads == 64 else 4,
        BLOCK=block,
        TOKEN_MAJOR=token_major,
        num_warps=num_warps,
        **_OPTIONS,
    )
    return scores_TK


def backward(grad_TK, logits_THK, idx_w_TH, valid_TK):
    """``(logits_THK's gradient, idx_w_TH's gradient)`` for the scores'
    gradient ``grad_TK``."""
    num_tokens, num_heads, num_slots = logits_THK.shape
    grad_logits_THK = torch.empty_like(logits_THK)
    grad_idx_w_TH = torch.empty_like(idx_w_TH)
    rows, groups = _BACKWARD_LAUNCH[num_heads, num_slots]
    _backward_kernel[(num_tokens * num_heads // (rows * groups),)](
        logits_THK,
        idx_w_TH,
        valid_TK,
        grad_TK.contiguous(),
        grad_logits_THK,
        grad_idx_w_TH,
        H=num_heads,
        K=num_slots,
        ROWS=rows,
        GROUPS=groups,
        num_warps=1,
        **_OPTIONS,
    )
    return grad_logits_THK, grad_idx_w_TH
