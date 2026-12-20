# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``gated_residual_add_residuals`` that match its native
reference bit for bit on the validated environment below.

Dims: T tokens, S = 4 residual streams, D model dim, C = S * D.

Native (eager) computes ``residual_TC + (update_TD * write_TS)`` with a bf16
mul and a bf16 add, each rounding once from fp32. Its backward passes the
output gradient on as the residual's gradient, and for the mul's two inputs
forms the bf16 products ``grad * write`` and ``grad * update`` on
``[T, S, D]`` and sums them (``sum_to_size``, ATen's reductions, fp32
accumulation, cast to bf16):

- the update's gradient over S, a strided dim of 4: each output starts 4
  accumulators at +0, adds one product into each, and adds the 4 in order,
  so four -0 products give +0;
- the write gates' gradient over D, a contiguous row of the T * S rows:
  ``W`` lanes per row (``_row_sum_lanes``: 32 from 16 rows on, more for
  fewer rows), lane w loading the 8-element vectors w, w + W, ...; element i
  of each vector adds into the lane's accumulator i, from +0; the 8
  accumulators add in order; the lanes combine by a halving tree.

Forward is one kernel. Backward is one kernel that reads the gradient once
and writes both sums; the residual's gradient is the output gradient itself.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0. These orders belong to ATen's reductions; other
torch builds can change them.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher
from torchtitan_kernels.kernels.triton.rmsnorm_order import split8

NUM_STREAMS = 4

# Launch shapes, tuned on GB300; they don't change the bits.
_FORWARD_COLUMNS = 256  # columns of D per forward program
_FORWARD_ROWS = 8  # tokens per forward program
_BACKWARD_TOKENS = 2  # tokens per backward program
_OPTIONS = dict(enable_fp_fusion=False)

_MAX_THREADS = 512  # ATen's reduction block size limit


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def _row_sum_lanes(rows: int, d: int) -> int:
    """The lanes per row of ATen's sum over the last dim of a contiguous bf16
    ``[rows, d]`` (setReduceConfig with 8-element vectors)."""
    dim0 = d // 8
    d0p = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1p = _last_pow2(rows) if rows < _MAX_THREADS else _MAX_THREADS
    width = min(d0p, 32)
    height = min(d1p, _MAX_THREADS // width)
    return min(d0p, _MAX_THREADS // height)


@triton.jit
def _bf16(x):
    # round to bf16, as each of native's bf16 ops does
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _lane_tree(s, BT: tl.constexpr, W: tl.constexpr):
    # [BT, W] -> [BT], W = 32, 64 or 128: lane i adds lane i + W / 2, then
    # i + W / 4, ..
    if W >= 128:
        s = tl.sum(tl.reshape(s, [BT, 2, 64]), axis=1)
    if W >= 64:
        s = tl.sum(tl.reshape(s, [BT, 2, 32]), axis=1)
    s = tl.sum(tl.reshape(s, [BT, 2, 16]), axis=1)
    s = tl.sum(tl.reshape(s, [BT, 2, 8]), axis=1)
    s = tl.sum(tl.reshape(s, [BT, 2, 4]), axis=1)
    s = tl.sum(tl.reshape(s, [BT, 2, 2]), axis=1)
    s = tl.sum(tl.reshape(s, [BT, 2, 1]), axis=1)
    return tl.reshape(s, [BT])


@triton.jit
def _row_sum(acc, BT: tl.constexpr, W: tl.constexpr):
    # [BT, W, 8] accumulators -> [BT]: each lane's 8 in order, then the lanes
    a0, a1, a2, a3, a4, a5, a6, a7 = split8(acc, BT, W)
    return _lane_tree(((((((a0 + a1) + a2) + a3) + a4) + a5) + a6) + a7, BT, W)


@TritonLauncher
@triton.jit
def _forward_kernel(
    UPDATE,
    RESIDUAL,
    WRITE,
    OUT,
    T,
    D: tl.constexpr,
    BR: tl.constexpr,
    CB: tl.constexpr,
):
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    rows = tl.program_id(1).to(tl.int64) * BR + tl.arange(0, BR)
    rmask = rows < T
    mask = rmask[:, None] & (cols < D)[None, :]
    update = tl.load(UPDATE + rows[:, None] * D + cols[None, :], mask=mask)
    update = update.to(tl.float32)
    for s in tl.static_range(4):
        write = tl.load(WRITE + rows * 4 + s, mask=rmask).to(tl.float32)
        offs = rows[:, None] * (4 * D) + s * D + cols[None, :]
        residual = tl.load(RESIDUAL + offs, mask=mask).to(tl.float32)
        out = residual + _bf16(update * write[:, None])
        tl.store(OUT + offs, out.to(tl.bfloat16), mask=mask)


@TritonLauncher
@triton.jit
def _backward_kernel(
    GRAD,
    UPDATE,
    WRITE,
    GRAD_UPDATE,
    GRAD_WRITE,
    T,
    D: tl.constexpr,
    W: tl.constexpr,
    BT: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    rmask = rows < T
    w0 = tl.load(WRITE + rows * 4, mask=rmask).to(tl.float32)[:, None, None]
    w1 = tl.load(WRITE + rows * 4 + 1, mask=rmask).to(tl.float32)[:, None, None]
    w2 = tl.load(WRITE + rows * 4 + 2, mask=rmask).to(tl.float32)[:, None, None]
    w3 = tl.load(WRITE + rows * 4 + 3, mask=rmask).to(tl.float32)[:, None, None]
    acc0 = tl.zeros([BT, W, 8], tl.float32)
    acc1 = tl.zeros([BT, W, 8], tl.float32)
    acc2 = tl.zeros([BT, W, 8], tl.float32)
    acc3 = tl.zeros([BT, W, 8], tl.float32)
    lane = tl.arange(0, W)
    e8 = tl.arange(0, 8)
    for j in range(tl.cdiv(D, W * 8)):
        # lane w's j-th vector: columns (j * W + w) * 8 + e
        cols = (j * W + lane)[None, :, None] * 8 + e8[None, None, :]
        mask = rmask[:, None, None] & (cols < D)
        update = tl.load(UPDATE + rows[:, None, None] * D + cols, mask=mask, other=0.0)
        update = update.to(tl.float32)
        offs = rows[:, None, None] * (4 * D) + cols
        g0 = tl.load(GRAD + offs, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(GRAD + offs + D, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(GRAD + offs + 2 * D, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(GRAD + offs + 3 * D, mask=mask, other=0.0).to(tl.float32)
        # The sum over S: 4 accumulators from +0, one product each, in order.
        grad_update = (
            ((0.0 + _bf16(g0 * w0)) + (0.0 + _bf16(g1 * w1))) + (0.0 + _bf16(g2 * w2))
        ) + (0.0 + _bf16(g3 * w3))
        tl.store(
            GRAD_UPDATE + rows[:, None, None] * D + cols,
            grad_update.to(tl.bfloat16),
            mask=mask,
        )
        # Masked columns add +0, which leaves an accumulator (never -0) as is.
        acc0 += _bf16(g0 * update)
        acc1 += _bf16(g1 * update)
        acc2 += _bf16(g2 * update)
        acc3 += _bf16(g3 * update)
    tl.store(GRAD_WRITE + rows * 4, _row_sum(acc0, BT, W).to(tl.bfloat16), mask=rmask)
    tl.store(
        GRAD_WRITE + rows * 4 + 1, _row_sum(acc1, BT, W).to(tl.bfloat16), mask=rmask
    )
    tl.store(
        GRAD_WRITE + rows * 4 + 2, _row_sum(acc2, BT, W).to(tl.bfloat16), mask=rmask
    )
    tl.store(
        GRAD_WRITE + rows * 4 + 3, _row_sum(acc3, BT, W).to(tl.bfloat16), mask=rmask
    )


def covers(update_TD, residual_TC, write_TS) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``update_TD``
    [T, D], ``residual_TC`` [T, 4 * D] and ``write_TS`` [T, 4], with T >= 1
    and D a multiple of 8 from 256 to 4096. There ATen's sum over D loads
    8-element vectors, and gives each row 32 to 128 lanes of one block."""
    return (
        update_TD.dtype == torch.bfloat16
        and residual_TC.dtype == torch.bfloat16
        and write_TS.dtype == torch.bfloat16
        and update_TD.dim() == 2
        and update_TD.shape[0] >= 1
        and update_TD.shape[1] % 8 == 0
        and 256 <= update_TD.shape[1] <= 4096
        and residual_TC.shape == (update_TD.shape[0], NUM_STREAMS * update_TD.shape[1])
        and write_TS.shape == (update_TD.shape[0], NUM_STREAMS)
        and update_TD.is_contiguous()
        and residual_TC.is_contiguous()
        and write_TS.is_contiguous()
    )


def forward(update_TD, residual_TC, write_TS):
    """``residual_TC + update_TD * write_TS`` per stream, bf16 ``[T, C]``."""
    t, d = update_TD.shape
    out = torch.empty_like(residual_TC)
    grid = (cdiv(d, _FORWARD_COLUMNS), cdiv(t, _FORWARD_ROWS))
    _forward_kernel[grid](
        update_TD,
        residual_TC,
        write_TS,
        out,
        t,
        D=d,
        BR=_FORWARD_ROWS,
        CB=_FORWARD_COLUMNS,
        num_warps=4,
        **_OPTIONS,
    )
    return out


def backward(grad_TC, update_TD, write_TS):
    """``(grad_update_TD, grad_write_TS)`` for ``forward``'s output gradient
    ``grad_TC`` (contiguous bf16)."""
    t, d = update_TD.shape
    grad_update = torch.empty_like(update_TD)
    grad_write = torch.empty_like(write_TS)
    _backward_kernel[(cdiv(t, _BACKWARD_TOKENS),)](
        grad_TC,
        update_TD,
        write_TS,
        grad_update,
        grad_write,
        t,
        D=d,
        W=_row_sum_lanes(t * NUM_STREAMS, d),
        BT=_BACKWARD_TOKENS,
        num_warps=4,
        **_OPTIONS,
    )
    return grad_update, grad_write
