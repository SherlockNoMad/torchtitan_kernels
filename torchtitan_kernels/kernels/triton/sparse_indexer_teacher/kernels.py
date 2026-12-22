# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``sparse_indexer_teacher`` that matches its native
reference bit for bit on the validated environment below.

Dims: T tokens, H heads (of this rank), K slots.

Native (eager) runs ``logits * softmax_scale`` (fp32, the scale rounded to
fp32), subtracts the LSE, fills invalid slots with -inf, takes ``exp``
(CUDA's accurate ``expf``), sums over H with ATen's reduction and divides by
``num_heads`` as a multiply by its fp32 reciprocal (ATen's division by a
scalar). One kernel does it all, rounding after each op as native does.

The sum over H is ATen's strided reduction of a contiguous fp32
``[T, H, K]`` over dim 1, which ATen lays out as the column sum of an
``[H, T * K]`` (its outputs are the T * K (token, slot) pairs; see
``kernels/triton/column_sum_order.py``). With K % 4 == 0 and T * K >= 128 it
has 4 outputs per thread and 32 threads along the outputs, so:

- H < 64: one thread adds the heads of an output, head h into accumulator
  h % 4, then chains the accumulators: ``((a0 + a1) + a2) + a3``.
- 64 <= H < 1024: 4 warps split the heads; warp y adds heads
  ``y + 4 (4 j + i)`` into accumulator i, chains them, and the warps fold
  as ``(y0 + y2) + (y1 + y3)``.

``column_sum_config(H, T * K)`` gives that layout (warps 1 or 4, one CTA),
and ``warp_tree`` the warps' fold.

Each program takes one token and a block of 128 slots. In the 4-warp layout
a block whose slots are all invalid reads none of its logits and stores +0,
what native's sum of exp(-inf) terms gives (``_skips_empty_blocks``). The
indexer pads a token's top-k with -1 after its candidates, so a token with
fewer than K candidates (early in its document) has blocks to skip.

Kernels are compiled without fp contraction (``enable_fp_fusion=False``)
and without flushing denormals (``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Native's order is a property of ATen's
reduction and the compiler it is built with; other torch builds or GPUs can
change it.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    warp_tree,
)

# The most heads the kernel takes (the largest H verified; ATen splits a sum
# over 1024 or more heads across CTAs too).
MAX_HEADS = 256

_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# Launch shape only; the order doesn't depend on it (tuned on GB300).
_LAUNCH = dict(BK=128, num_warps=2)


# num_heads stays a runtime int (Triton would make a 1 a constant).
@triton.jit(do_not_specialize=["num_heads"])
def _teacher_kernel(
    LOGITS,
    LSE,
    VALID,
    OUT,
    lse_stride_t,
    lse_stride_h,
    softmax_scale,
    num_heads,
    K,
    H: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    EVEN_H: tl.constexpr,
    EVEN_K: tl.constexpr,
    SKIP: tl.constexpr,
):
    # Token t, slots [k0, k0 + BK): warp y of ATen's BH adds heads
    # y + BH (4 j + i) into accumulator i ([BH, BK] each). EVEN_H: 4 BH
    # divides H (no head mask); EVEN_K: BK divides K (no slot mask).
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BK + tl.arange(0, BK)
    if EVEN_K:
        valid = tl.load(VALID + t * K + cols) != 0
    else:
        cmask = cols < K
        valid = tl.load(VALID + t * K + cols, mask=cmask, other=0) != 0
    y = tl.arange(0, BH)
    acc = ()
    for _ in tl.static_range(4):
        acc = acc + (tl.zeros([BH, BK], tl.float32),)
    num_j = triton.cdiv(H, 4 * BH)
    if SKIP:
        # A block without a valid slot reads no logits: native's sum there
        # adds exp(-inf) = +0 terms, +0 like the zero accumulators (and
        # +0 * inv).
        num_j = tl.where(tl.sum(valid.to(tl.int32), axis=0) > 0, num_j, 0)
    # Pipelined: the next heads' loads are in flight while exp runs (launch
    # shape only).
    for j in tl.range(num_j, num_stages=3):
        new_acc = ()
        for i in tl.static_range(4):
            h = y + BH * (4 * j + i)
            ptrs = LOGITS + (t * H + h[:, None]) * K + cols[None, :]
            # Each logit is read once: evict its line first.
            if EVEN_H:
                if EVEN_K:
                    x = tl.load(ptrs, eviction_policy="evict_first")
                else:
                    x = tl.load(
                        ptrs,
                        mask=cmask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                lse = tl.load(LSE + t * lse_stride_t + h * lse_stride_h)
            else:
                hmask = h < H
                if EVEN_K:
                    mask = hmask[:, None]
                else:
                    mask = hmask[:, None] & cmask[None, :]
                x = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
                lse = tl.load(
                    LSE + t * lse_stride_t + h * lse_stride_h, mask=hmask, other=0.0
                )
            x = x * softmax_scale - lse[:, None]
            p = libdevice.exp(tl.where(valid[None, :], x, float("-inf")))
            if EVEN_H:
                new_acc = new_acc + (acc[i] + p,)
            else:
                new_acc = new_acc + (tl.where(hmask[:, None], acc[i] + p, acc[i]),)
        acc = new_acc
    total = warp_tree(((acc[0] + acc[1]) + acc[2]) + acc[3], BH, BK)
    # ATen's division by a scalar: a multiply by its fp32 reciprocal.
    inv = tl.math.div_rn(tl.full([], 1.0, tl.float32), num_heads.to(tl.float32))
    if EVEN_K:
        tl.store(OUT + t * K + cols, total * inv)
    else:
        tl.store(OUT + t * K + cols, total * inv, mask=cmask)


def _skips_empty_blocks(h: int, k: int, warps: int) -> bool:
    """Whether blocks without a valid slot skip their logits. The test makes
    a block's loads wait for its valid slots, which pays off in ATen's 4-warp
    layout (H >= 64: 16 heads a step, 4 or more steps) with at most one of
    the head and slot masks (measured on GB300). Fewer heads, or both masks,
    read every block."""
    return warps == 4 and (h % (4 * warps) == 0 or k % _LAUNCH["BK"] == 0)


def covers(
    logits_THK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    *,
    num_heads: int,
) -> bool:
    """Whether the kernel takes the inputs: contiguous fp32 ``logits_THK``
    with T >= 1, 1 <= H <= ``MAX_HEADS``, K % 4 == 0 and T * K >= 128
    (ATen's layout depends on both), fp32 ``attn_lse_TH`` (any strides),
    contiguous bool ``valid_TK``, 1 <= num_heads < 2^24, and no input that
    requires grad (the kernel has no backward)."""
    if logits_THK.dim() != 3:
        return False
    t, h, k = logits_THK.shape
    return (
        logits_THK.dtype == attn_lse_TH.dtype == torch.float32
        and valid_TK.dtype == torch.bool
        and logits_THK.is_contiguous()
        and valid_TK.is_contiguous()
        and not logits_THK.requires_grad
        and not attn_lse_TH.requires_grad
        and attn_lse_TH.shape == (t, h)
        and valid_TK.shape == (t, k)
        and t >= 1
        and 1 <= h <= MAX_HEADS
        and k % 4 == 0
        and t * k >= 128
        and logits_THK.numel() < 2**31
        and 1 <= num_heads < 2**24
    )


def forward(
    logits_THK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    *,
    softmax_scale: float,
    num_heads: int,
) -> torch.Tensor:
    """The target weights ``[T, K]`` fp32, for inputs ``covers`` takes."""
    t, h, k = logits_THK.shape
    warps, ctas, _ = column_sum_config(h, t * k, logits_THK.device)
    assert ctas == 1 and warps in (1, 4), (warps, ctas)
    out = torch.empty(t, k, device=logits_THK.device, dtype=torch.float32)
    bk = _LAUNCH["BK"]
    _teacher_kernel[(t, triton.cdiv(k, bk))](
        logits_THK,
        attn_lse_TH,
        valid_TK,
        out,
        attn_lse_TH.stride(0),
        attn_lse_TH.stride(1),
        softmax_scale,
        num_heads,
        k,
        H=h,
        BH=warps,
        EVEN_H=h % (4 * warps) == 0,
        EVEN_K=k % bk == 0,
        SKIP=_skips_empty_blocks(h, k, warps),
        **_LAUNCH,
        **_OPTIONS,
    )
    return out
