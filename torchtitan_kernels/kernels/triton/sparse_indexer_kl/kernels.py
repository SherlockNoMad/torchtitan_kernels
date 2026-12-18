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
kernels write the same per-slot values in one pass per row, and the custom
op sums them with the same ATen call, so the loss sums in native's order at
every T. They reproduce log_softmax's sums:

- Forward (K <= 2048): lane l of a warp adds ``exp(x - max)`` over slots
  l, l + 32, l + 64, ... in order; the 32 lanes combine by a butterfly
  (offsets 16, 8, .., 1), a halving tree. ``log_q = (x - max) - log(sum)``.
- Backward, the row sum ``S`` of log_softmax's output gradient: for
  K <= 1024 in the forward's lane order; for K = 2048, 256 lanes, lane t
  adds the elements of its 4-vectors t and t + 256 in order, then a halving
  tree within each warp and over the 8 warps. The gradient is
  ``fma(-exp(log_q), S, g_slot)`` on valid slots (native's multiply and
  subtraction contracted to one fma), 0 elsewhere.

A row's max doesn't change the bits: it is exact without NaNs, and a NaN
logit in a valid slot makes the row's sum, so every log-prob, NaN.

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
def _forward_kernel(
    LOGITS,
    VALID,
    T_,
    W,
    OUT,
    MAX,
    LOG_SUM,
    one,
    K: tl.constexpr,
    MASS_WEIGHTED: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """One row per program (one warp)."""
    row = tl.program_id(0).to(tl.int64)
    base = row * K
    NUM_ITERS: tl.constexpr = K // 32
    lanes = _lane_offsets(one, NUM_ITERS)
    valid = tl.load(VALID + base + lanes) != 0
    any_valid = tl.max(tl.max(valid.to(tl.int32), axis=1), axis=0) != 0
    x = tl.where(valid, tl.load(LOGITS + base + lanes), _NEG_INF)
    x = tl.where(any_valid, x, 0.0)
    mx = tl.max(tl.max(x, axis=1), axis=0)
    log_sum = libdevice.log(_lane_sum(libdevice.exp(x - mx), NUM_ITERS))
    offs = tl.arange(0, CHUNK)
    for c in tl.static_range(0, K, CHUNK):
        valid_c = tl.load(VALID + base + c + offs) != 0
        x_c = tl.where(valid_c, tl.load(LOGITS + base + c + offs), _NEG_INF)
        x_c = tl.where(any_valid, x_c, 0.0)
        log_q = tl.where(valid_c, (x_c - mx) - log_sum, 0.0)
        t = tl.load(T_ + base + c + offs)
        if MASS_WEIGHTED:
            w = tl.load(W + base + c + offs)
        else:
            w = t
        out = tl.where(valid_c, _xlogy(w, t) - w * log_q, 0.0)
        tl.store(OUT + base + c + offs, out)
    tl.store(MAX + row, mx)
    tl.store(LOG_SUM + row, log_sum)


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
    any_valid = tl.max(tl.max(valid.to(tl.int32), axis=1), axis=0) != 0
    row_sum = _lane_sum(
        tl.where(valid, neg_grad * tl.load(W + base + lanes), 0.0), NUM_ITERS
    )
    offs = tl.arange(0, CHUNK)
    for c in tl.static_range(0, K, CHUNK):
        g_slot, log_q, valid_c = _slot_grad(
            LOGITS, VALID, W, base, c + offs, any_valid, mx, log_sum, neg_grad
        )
        grad = tl.where(valid_c, tl.fma(-libdevice.exp(log_q), row_sum, g_slot), 0.0)
        tl.store(GRAD_LOGITS + base + c + offs, grad)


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


def forward(p_TK, t_TK, logits_TK, slot_valid_TK, *, mass_weighted: bool):
    """``(loss, max_T, log_sum_T)``: the summed KL, then each row's
    log_softmax max and log-sum, which ``backward`` takes."""
    num_tokens, num_slots = logits_TK.shape
    out_TK = torch.empty_like(logits_TK)
    f32 = dict(device=logits_TK.device, dtype=torch.float32)
    max_T, log_sum_T = torch.empty(num_tokens, **f32), torch.empty(num_tokens, **f32)
    _forward_kernel[(num_tokens,)](
        logits_TK,
        slot_valid_TK,
        t_TK,
        p_TK if mass_weighted else t_TK,
        out_TK,
        max_T,
        log_sum_T,
        1,
        K=num_slots,
        MASS_WEIGHTED=mass_weighted,
        # Launch shape only: tuned on GB300.
        CHUNK=512 if num_slots == 2048 else 256,
        num_warps=1,
        **_OPTIONS,
    )
    # The same ATen sum over every slot as native's.
    return out_TK.sum(), max_T, log_sum_T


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
