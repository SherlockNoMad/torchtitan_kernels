# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``deepseek_v4_hc_pre_mixes`` around its GEMM that match
its native reference bit for bit on the validated environment below.

Native, ``F.linear(x, hc_fn) * rsqrt(x.square().mean(-1, keepdim=True) +
eps)`` with fp32 ``x`` ``[T, F]``, runs one ATen kernel per op forward:
``fl(x * x)``, the mean over F (ATen's row sum of that contiguous ``[T, F]``
times its mean factor), ``+ eps``, ``rsqrt`` (``r``), the GEMM ``L`` and the
product ``fl(L * r)``. Autograd's backward, with ``g`` the output gradient:

- the product's: ``fl(g * r)`` into the GEMM's backward (two GEMMs), and
  ``r``'s gradient ``gr``, the sum over C of ``fl(g * L)`` (``sum_to_size``);
- rsqrt's ``fl(fl(-0.5 * gr) * fl(fl(r * r) * r))``; ``+ eps`` passes it on;
  the mean's ``c = fl(. * fl(1 / F))`` (ATen divides by a scalar with its
  reciprocal), broadcast over the row;
- the square's: ``x``'s second gradient term ``fl(c * fl(2 * x))``, which
  autograd adds after the GEMM's.

The triton backend runs native's GEMM itself and these kernels for the rest,
one pass over ``x`` each way: the forward, after the GEMM, adds each row's
``fl(x * x)`` in ATen's order, then writes ``r`` and the product; the
backward writes the square's term from ``gr`` and ``r`` (the backward's
``fl(g * r)`` and ``gr`` are native's ops, ``gr`` a sum over C = 24).

ATen's sum over the last dim of a contiguous fp32 ``[T, F]`` follows
``kernels/triton/row_sum_order.py``: ``config`` up to F = 16384; past it (it
stops there) ATen keeps the layout it has at 16384, a block of 16 warps of 32
lanes splitting each row (512 lanes), which these kernels take up to
``MAX_ROW_LEN``, checked bitwise against ``torch.mean`` on the target. Lane
l adds the 16-byte vectors l, l + 512, ... into 4 accumulators from +0, then
``((a0 + a1) + a2) + a3``, a halving tree over each warp's 32 lanes and one
over the 16 warps (``lane_chain``, ``lane_tree``). The mean multiplies by
``row_sum_order.mean_factor``. A tensor past 2^31 bytes is reduced in parts
of whole rows, which doesn't change a row's order.

No op contracts into an fma (``enable_fp_fusion=False``); rsqrt is
libdevice's, as ATen's, compiled without flushing denormals
(``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0. The sums' order belongs to ATen's reduction; other
torch builds or GPUs can change it.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree

# Every launch: no multiply and add contracted into an fma, denormals kept.
_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
_VEC = 4  # fp32 values per 16-byte vector of ATen's row sum
# Longest row these kernels take, past row_sum_order's 16384: checked against
# torch.mean on the target (deepseek_v4_pro's F = 28672 among others).
MAX_ROW_LEN = 32768
# Launch shapes, tuned on GB300 at the models' F; they don't change the bits.
_FORWARD_ROWS, _FORWARD_WARPS = 1, 16  # rows per program, warps
_BACKWARD_ROWS, _BACKWARD_COLS, _BACKWARD_WARPS = 1, 8192, 8


def row_layout(num_rows: int, row_len: int) -> row_sum_order.RowSumConfig | None:
    """ATen's layout for the sum over the last dim of a contiguous fp32
    ``[num_rows, row_len]``, or None where these kernels don't model it:
    ``row_sum_order.config`` up to its 16384, then 16 warps of 32 lanes per
    row up to ``MAX_ROW_LEN`` (from ``row_sum_order.MIN_ROWS`` rows, a
    multiple of 4)."""
    if row_len <= 16384:
        return row_sum_order.config(num_rows, row_len, element_size=4)
    if num_rows < row_sum_order.MIN_ROWS or row_len % _VEC or row_len > MAX_ROW_LEN:
        return None
    return row_sum_order.RowSumConfig(lanes=512, vec=_VEC, warps=16)


@triton.jit
def _forward_kernel(
    X,
    L,
    OUT,
    R,
    T,
    stride_l0,
    stride_l1,
    stride_o0,
    stride_o1,
    factor,
    eps,
    F: tl.constexpr,
    C: tl.constexpr,
    CB: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
    BM: tl.constexpr,
):
    # BM rows: r from the sum of fl(x * x), then the product with the GEMM's
    # rows. Step k is each row's vectors k n .. k n + n - 1 (n = LANES, 4
    # values each), [BM, 4 n]: one per thread of ATen's row, added in order.
    STEP: tl.constexpr = 4 * LANES
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < T
    base = (rows * F)[:, None]
    step = tl.arange(0, STEP)[None, :]
    acc = tl.zeros([BM, STEP], tl.float32)
    # Columns past F load 0, which leaves an accumulator unchanged. The rows
    # stream past L2 (evict_first): faster right after the GEMM.
    for k in range(0, tl.cdiv(F, STEP)):
        cols = k * STEP + step
        mask = rmask[:, None] & (cols < F)
        x = tl.load(
            X + base + cols, mask=mask, other=0.0, eviction_policy="evict_first"
        )
        acc += x * x
    total = lane_tree(lane_chain(acc, BM, LANES, 4), BM, LANES, WARPS)
    r = libdevice.rsqrt(total * factor + eps)
    tl.store(R + rows, r, mask=rmask)
    c = tl.arange(0, CB)[None, :]
    cmask = rmask[:, None] & (c < C)
    logits = tl.load(L + rows[:, None] * stride_l0 + c * stride_l1, mask=cmask)
    tl.store(
        OUT + rows[:, None] * stride_o0 + c * stride_o1, logits * r[:, None], mask=cmask
    )


@triton.jit
def _square_grad_kernel(
    X,
    R,
    GR,
    GX,
    T,
    stride_gr,
    inv_f,
    F: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # A [BM, BN] block of x's square term: c (rsqrt's and the mean's backward
    # of the row's gr), then fl(c * fl(2 * x)).
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < T
    r = tl.load(R + rows, mask=rmask, other=0.0)
    gr = tl.load(GR + rows * stride_gr, mask=rmask, other=0.0)
    c = (((gr * -0.5) * ((r * r) * r)) * inv_f)[:, None]
    cols = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)[None, :]
    mask = rmask[:, None] & (cols < F)
    offs = (rows * F)[:, None] + cols
    x = tl.load(X + offs, mask=mask, other=0.0, eviction_policy="evict_first")
    tl.store(GX + offs, c * (x * 2.0), mask=mask, cache_modifier=".cs")


def covers(x: torch.Tensor, hc_fn: torch.Tensor) -> bool:
    """Whether these kernels take the inputs: a contiguous fp32 CUDA ``x``
    ``[T, F]`` whose rows start 16-byte aligned (as ATen's vectorized row
    sum assumes), with T >= 16 and F a multiple of 4 from 128 to
    ``MAX_ROW_LEN``, and an fp32 ``hc_fn`` ``[C, F]`` on its device."""
    return (
        x.dtype == torch.float32
        and x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and x.storage_offset() % _VEC == 0
        and hc_fn.dtype == torch.float32
        and hc_fn.device == x.device
        and hc_fn.dim() == 2
        and hc_fn.shape[1] == x.shape[1]
        and row_layout(*x.shape) is not None
    )


def forward(
    x: torch.Tensor, logits_TC: torch.Tensor, *, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mixes_TC, r_T1)``: the GEMM's ``logits_TC`` times ``r_T1 =
    rsqrt(mean(x * x, -1, keepdim=True) + eps)``, and ``r_T1``, as native's."""
    t, f = x.shape
    lanes, _, warps = row_layout(t, f)
    out = torch.empty_like(logits_TC)
    r = torch.empty(t, 1, device=x.device, dtype=torch.float32)
    _forward_kernel[(triton.cdiv(t, _FORWARD_ROWS),)](
        x,
        logits_TC,
        out,
        r,
        t,
        *logits_TC.stride(),
        *out.stride(),
        row_sum_order.mean_factor(t, f),
        eps,
        F=f,
        C=logits_TC.shape[1],
        CB=triton.next_power_of_2(logits_TC.shape[1]),
        LANES=lanes,
        WARPS=warps,
        BM=_FORWARD_ROWS,
        num_warps=_FORWARD_WARPS,
        **_OPTIONS,
    )
    return out, r


def backward(grad_r_T1: torch.Tensor, x: torch.Tensor, r_T1: torch.Tensor):
    """``x``'s gradient term through the square, from ``r``'s gradient."""
    t, f = x.shape
    grad_x = torch.empty_like(x)
    grid = (triton.cdiv(t, _BACKWARD_ROWS), triton.cdiv(f, _BACKWARD_COLS))
    _square_grad_kernel[grid](
        x,
        r_T1,
        grad_r_T1,
        grad_x,
        t,
        grad_r_T1.stride(0),
        float(np.float32(1) / np.float32(f)),
        F=f,
        BM=_BACKWARD_ROWS,
        BN=_BACKWARD_COLS,
        num_warps=_BACKWARD_WARPS,
        **_OPTIONS,
    )
    return grad_x
