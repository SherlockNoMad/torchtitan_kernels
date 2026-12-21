# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``deepseek_v4_hc_pre_reduce`` that match its native
reference bit for bit on the validated environment below.

Dims: T tokens, M = 4 HC branches, D model dim.

Native (eager) computes ``y[t] = sum_m pre[t, m] * x[t, m]`` on fp32 ``x``
and rounds once to ``out_dtype`` (bf16). The sum over ``m`` is ATen's
reduction over a strided dim of 4: 4 accumulators from +0, one product each,
added in order. Its backward, with ``g`` the output gradient in fp32:

- ``x``'s gradient: ``pre[t, m] * g[t]``, fp32 ``[T, M, D]``;
- ``pre``'s gradient: the fp32 products ``g[t, d] * x[t, m, d]`` summed over
  D by ATen's sum over the last dim of a contiguous fp32 ``[4 T, D]``: ``L``
  lanes per row (``_lanes``: 32 from 16 rows on, 64 for 8 to 15, 128 for 4
  to 7), lane l adding element e of the 4-element vectors l, l + L, ...
  into its accumulator e from +0; the 4 accumulators in order
  (``lane_chain``); the lanes by a halving tree (``tree``).

Forward is one kernel; backward is one kernel that reads the gradient once
and writes both gradients, looping over D in steps of ``4 L`` columns.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0. These orders belong to ATen's reductions; other
torch builds can change them.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, tree

M = 4  # HC branches

# ATen's sum over D splits a row across warps once a lane would hold
# min(16 x rows per block, 256) values (from D = 8068 at 4 rows), and sums
# rows under 128 in another order; neither is modeled.
MIN_D = 128
MAX_D = 8064

# Launch shapes, tuned on GB300; they don't change the bits.
_FORWARD_COLUMNS = 512  # columns of D per forward program
_FORWARD_ROWS = 2  # tokens per forward program
_BACKWARD_TOKENS = 2  # tokens per backward program
_BACKWARD_WARPS = 2
_BACKWARD_STAGES = 4  # software-pipelining depth of the loop over D
_FORWARD_WARPS = 4
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)

_MAX_THREADS = 512  # ATen's reduction block size limit


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def _lanes(rows: int, d: int) -> int:
    """The lanes per row of ATen's sum over the last dim of a contiguous fp32
    ``[rows, d]`` (setReduceConfig with 4-element vectors), for ``d`` in
    ``[MIN_D, MAX_D]``, where no row splits across warps."""
    dim0 = d // 4
    d0 = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1 = _last_pow2(rows) if rows < _MAX_THREADS else _MAX_THREADS
    width = min(d0, 32)
    height = min(d1, _MAX_THREADS // width)
    return min(d0, _MAX_THREADS // height)


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    PRE,
    OUT,
    T,
    D: tl.constexpr,
    BR: tl.constexpr,
    CB: tl.constexpr,
):
    # Tokens on grid axis 0, which takes 2^31 - 1 programs.
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * CB + tl.arange(0, CB)
    rmask = rows < T
    mask = rmask[:, None] & (cols < D)[None, :]
    xo = rows[:, None] * (4 * D) + cols[None, :]
    p0 = tl.load(PRE + rows * 4, mask=rmask)[:, None]
    p1 = tl.load(PRE + rows * 4 + 1, mask=rmask)[:, None]
    p2 = tl.load(PRE + rows * 4 + 2, mask=rmask)[:, None]
    p3 = tl.load(PRE + rows * 4 + 3, mask=rmask)[:, None]
    x0 = tl.load(X + xo, mask=mask)
    x1 = tl.load(X + xo + D, mask=mask)
    x2 = tl.load(X + xo + 2 * D, mask=mask)
    x3 = tl.load(X + xo + 3 * D, mask=mask)
    # ATen's sum over a strided dim of 4: 4 accumulators from +0, one product
    # each, added in order.
    y = (((0.0 + p0 * x0) + (0.0 + p1 * x1)) + (0.0 + p2 * x2)) + (0.0 + p3 * x3)
    tl.store(
        OUT + rows[:, None] * D + cols[None, :],
        y.to(OUT.dtype.element_ty),
        mask=mask,
    )


@TritonLauncher
@triton.jit
def _backward_kernel(
    G,
    X,
    PRE,
    GX,
    GPRE,
    T,
    D: tl.constexpr,
    LANES: tl.constexpr,
    BT: tl.constexpr,
    STAGES: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    rmask = rows < T
    p0 = tl.load(PRE + rows * 4, mask=rmask)[:, None]
    p1 = tl.load(PRE + rows * 4 + 1, mask=rmask)[:, None]
    p2 = tl.load(PRE + rows * 4 + 2, mask=rmask)[:, None]
    p3 = tl.load(PRE + rows * 4 + 3, mask=rmask)[:, None]
    # pre's rows (t, m), LANES lanes of 4 columns each
    a0 = tl.zeros([BT, 4 * LANES], tl.float32)
    a1 = tl.zeros([BT, 4 * LANES], tl.float32)
    a2 = tl.zeros([BT, 4 * LANES], tl.float32)
    a3 = tl.zeros([BT, 4 * LANES], tl.float32)
    c = tl.arange(0, 4 * LANES)
    for k in tl.range(0, tl.cdiv(D, 4 * LANES), num_stages=STAGES):
        cols = k * (4 * LANES) + c
        mask = rmask[:, None] & (cols < D)[None, :]
        g = tl.load(G + rows[:, None] * D + cols[None, :], mask=mask, other=0.0)
        g = g.to(tl.float32)
        xo = rows[:, None] * (4 * D) + cols[None, :]
        x0 = tl.load(X + xo, mask=mask, other=0.0)
        x1 = tl.load(X + xo + D, mask=mask, other=0.0)
        x2 = tl.load(X + xo + 2 * D, mask=mask, other=0.0)
        x3 = tl.load(X + xo + 3 * D, mask=mask, other=0.0)
        tl.store(GX + xo, g * p0, mask=mask)
        tl.store(GX + xo + D, g * p1, mask=mask)
        tl.store(GX + xo + 2 * D, g * p2, mask=mask)
        tl.store(GX + xo + 3 * D, g * p3, mask=mask)
        # Masked columns add +0, which leaves an accumulator (never -0) as is.
        a0 += g * x0
        a1 += g * x1
        a2 += g * x2
        a3 += g * x3
    tl.store(GPRE + rows * 4, tree(lane_chain(a0, BT, LANES, 4), BT, LANES), mask=rmask)
    tl.store(
        GPRE + rows * 4 + 1, tree(lane_chain(a1, BT, LANES, 4), BT, LANES), mask=rmask
    )
    tl.store(
        GPRE + rows * 4 + 2, tree(lane_chain(a2, BT, LANES, 4), BT, LANES), mask=rmask
    )
    tl.store(
        GPRE + rows * 4 + 3, tree(lane_chain(a3, BT, LANES, 4), BT, LANES), mask=rmask
    )


def covers(x_TMD, pre_TM, *, out_dtype) -> bool:
    """Whether these kernels take the inputs: contiguous CUDA fp32 ``x_TMD``
    [T, 4, D] and ``pre_TM`` [T, 4], ``out_dtype`` bf16, with T >= 1 and D a
    multiple of 4 from 128 to 8064. There ATen's fp32 sum over D loads
    4-element vectors and gives each row 32 to 128 lanes of one warp-unsplit
    block."""
    if not (
        x_TMD.is_cuda
        and pre_TM.is_cuda
        and x_TMD.dim() == 3
        and x_TMD.dtype == torch.float32
        and pre_TM.dtype == torch.float32
        and out_dtype == torch.bfloat16
    ):
        return False
    t, m, d = x_TMD.shape
    return (
        t >= 1
        and m == M
        and d % 4 == 0
        and MIN_D <= d <= MAX_D
        and pre_TM.shape == (t, M)
        and x_TMD.is_contiguous()
        and pre_TM.is_contiguous()
    )


def forward(x_TMD, pre_TM, out_dtype):
    """``sum_m pre[:, m] * x[:, m]``, ``[T, D]`` in ``out_dtype``."""
    t, _, d = x_TMD.shape
    out = x_TMD.new_empty(t, d, dtype=out_dtype)
    grid = (cdiv(t, _FORWARD_ROWS), cdiv(d, _FORWARD_COLUMNS))
    _forward_kernel[grid](
        x_TMD,
        pre_TM,
        out,
        t,
        D=d,
        BR=_FORWARD_ROWS,
        CB=_FORWARD_COLUMNS,
        num_warps=_FORWARD_WARPS,
        **_OPTIONS,
    )
    return out


def backward(grad_TD, x_TMD, pre_TM):
    """``(grad_x, grad_pre)``, fp32, for ``forward``'s output gradient
    ``grad_TD`` (contiguous)."""
    t, _, d = x_TMD.shape
    grad_x = torch.empty_like(x_TMD)
    grad_pre = torch.empty_like(pre_TM)
    _backward_kernel[(cdiv(t, _BACKWARD_TOKENS),)](
        grad_TD,
        x_TMD,
        pre_TM,
        grad_x,
        grad_pre,
        t,
        D=d,
        LANES=_lanes(t * M, d),
        BT=_BACKWARD_TOKENS,
        STAGES=_BACKWARD_STAGES,
        num_warps=_BACKWARD_WARPS,
        **_OPTIONS,
    )
    return grad_x, grad_pre
