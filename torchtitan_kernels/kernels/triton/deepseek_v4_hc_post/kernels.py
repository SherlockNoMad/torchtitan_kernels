# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``deepseek_v4_hc_post`` that match its native reference
bit for bit on the validated environment below.

Dims: T tokens, M = 4 HC branches, D model dim.

Native (eager) computes ``y[t, j] = post[t, j] * x[t] + sum_i comb[t, i, j] *
residual[t, i]`` in fp32 and rounds once to bf16. The sum over ``i`` is
ATen's reduction over a strided dim of 4: 4 accumulators from +0, one product
each, added in order. Its backward, with ``g`` the output gradient in fp32:

- ``x``'s and ``residual``'s gradients: the fp32 products ``g[t, j] *
  post[t, j]`` and ``g[t, j] * comb[t, i, j]``, summed over ``j`` the same way
  (autograd's ``sum_to_size`` over the broadcast dim), rounded once to bf16;
- ``post``'s and ``comb``'s gradients: the fp32 products ``g[t, j, d] *
  x[t, d]`` and ``g[t, j, d] * residual[t, i, d]``, summed over D by ATen's
  sum over the last dim of a contiguous fp32 ``[rows, D]`` (rows = 4 T and
  16 T): ``L`` lanes per row (``_lanes``: 32 from 16 rows on, 64 for 8 to 15,
  128 for 4 to 7), lane l adding element e of the 4-element vectors l, l + L,
  ... into its accumulator e from +0; the 4 accumulators in order
  (``lane_chain``); the lanes by a halving tree (``tree``).

Forward is one kernel. Backward is one kernel that reads the gradient once
and writes all four gradients, looping over D in 128-column steps (32 lanes
of 4-element vectors); below 4 tokens ``post``'s rows take 64 or 128 lanes,
and a second kernel sums them.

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


@triton.jit
def _fold4(p0, p1, p2, p3):
    # ATen's sum over a strided dim of 4: 4 accumulators from +0, one value
    # each, added in order.
    return (((0.0 + p0) + (0.0 + p1)) + (0.0 + p2)) + (0.0 + p3)


@triton.jit
def _row_sum(acc, BT: tl.constexpr, LANES: tl.constexpr):
    # [BT, 4 * LANES] accumulators -> [BT]
    return tree(lane_chain(acc, BT, LANES, 4), BT, LANES)


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    RES,
    POST,
    COMB,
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
    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask).to(tl.float32)
    res = rows[:, None] * (4 * D) + cols[None, :]
    r0 = tl.load(RES + res, mask=mask).to(tl.float32)
    r1 = tl.load(RES + res + D, mask=mask).to(tl.float32)
    r2 = tl.load(RES + res + 2 * D, mask=mask).to(tl.float32)
    r3 = tl.load(RES + res + 3 * D, mask=mask).to(tl.float32)
    for j in tl.static_range(4):
        post = tl.load(POST + rows * 4 + j, mask=rmask)[:, None]
        c0 = tl.load(COMB + rows * 16 + j, mask=rmask)[:, None]
        c1 = tl.load(COMB + rows * 16 + 4 + j, mask=rmask)[:, None]
        c2 = tl.load(COMB + rows * 16 + 8 + j, mask=rmask)[:, None]
        c3 = tl.load(COMB + rows * 16 + 12 + j, mask=rmask)[:, None]
        y = post * x + _fold4(c0 * r0, c1 * r1, c2 * r2, c3 * r3)
        tl.store(OUT + res + j * D, y.to(tl.bfloat16), mask=mask)


@TritonLauncher
@triton.jit
def _backward_kernel(
    G,
    X,
    RES,
    POST,
    COMB,
    GX,
    GRES,
    GPOST,
    GCOMB,
    T,
    D: tl.constexpr,
    SUM_POST: tl.constexpr,
    BT: tl.constexpr,
    STAGES: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    rmask = rows < T
    # post[t, j] and comb[t, i, j], [BT, 1] each
    p0 = tl.load(POST + rows * 4, mask=rmask)[:, None]
    p1 = tl.load(POST + rows * 4 + 1, mask=rmask)[:, None]
    p2 = tl.load(POST + rows * 4 + 2, mask=rmask)[:, None]
    p3 = tl.load(POST + rows * 4 + 3, mask=rmask)[:, None]
    c00 = tl.load(COMB + rows * 16, mask=rmask)[:, None]
    c01 = tl.load(COMB + rows * 16 + 1, mask=rmask)[:, None]
    c02 = tl.load(COMB + rows * 16 + 2, mask=rmask)[:, None]
    c03 = tl.load(COMB + rows * 16 + 3, mask=rmask)[:, None]
    c10 = tl.load(COMB + rows * 16 + 4, mask=rmask)[:, None]
    c11 = tl.load(COMB + rows * 16 + 5, mask=rmask)[:, None]
    c12 = tl.load(COMB + rows * 16 + 6, mask=rmask)[:, None]
    c13 = tl.load(COMB + rows * 16 + 7, mask=rmask)[:, None]
    c20 = tl.load(COMB + rows * 16 + 8, mask=rmask)[:, None]
    c21 = tl.load(COMB + rows * 16 + 9, mask=rmask)[:, None]
    c22 = tl.load(COMB + rows * 16 + 10, mask=rmask)[:, None]
    c23 = tl.load(COMB + rows * 16 + 11, mask=rmask)[:, None]
    c30 = tl.load(COMB + rows * 16 + 12, mask=rmask)[:, None]
    c31 = tl.load(COMB + rows * 16 + 13, mask=rmask)[:, None]
    c32 = tl.load(COMB + rows * 16 + 14, mask=rmask)[:, None]
    c33 = tl.load(COMB + rows * 16 + 15, mask=rmask)[:, None]
    # Row sums over D, 32 lanes of 4 columns each: post's rows (t, j) and
    # comb's rows (t, i, j).
    ap0 = tl.zeros([BT, 128], tl.float32)
    ap1 = tl.zeros([BT, 128], tl.float32)
    ap2 = tl.zeros([BT, 128], tl.float32)
    ap3 = tl.zeros([BT, 128], tl.float32)
    a00 = tl.zeros([BT, 128], tl.float32)
    a01 = tl.zeros([BT, 128], tl.float32)
    a02 = tl.zeros([BT, 128], tl.float32)
    a03 = tl.zeros([BT, 128], tl.float32)
    a10 = tl.zeros([BT, 128], tl.float32)
    a11 = tl.zeros([BT, 128], tl.float32)
    a12 = tl.zeros([BT, 128], tl.float32)
    a13 = tl.zeros([BT, 128], tl.float32)
    a20 = tl.zeros([BT, 128], tl.float32)
    a21 = tl.zeros([BT, 128], tl.float32)
    a22 = tl.zeros([BT, 128], tl.float32)
    a23 = tl.zeros([BT, 128], tl.float32)
    a30 = tl.zeros([BT, 128], tl.float32)
    a31 = tl.zeros([BT, 128], tl.float32)
    a32 = tl.zeros([BT, 128], tl.float32)
    a33 = tl.zeros([BT, 128], tl.float32)
    c = tl.arange(0, 128)
    for k in tl.range(0, tl.cdiv(D, 128), num_stages=STAGES):
        cols = k * 128 + c
        mask = rmask[:, None] & (cols < D)[None, :]
        xo = rows[:, None] * D + cols[None, :]
        ro = rows[:, None] * (4 * D) + cols[None, :]
        x = tl.load(X + xo, mask=mask, other=0.0).to(tl.float32)
        g0 = tl.load(G + ro, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(G + ro + D, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G + ro + 2 * D, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G + ro + 3 * D, mask=mask, other=0.0).to(tl.float32)
        r0 = tl.load(RES + ro, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(RES + ro + D, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(RES + ro + 2 * D, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(RES + ro + 3 * D, mask=mask, other=0.0).to(tl.float32)
        gx = _fold4(g0 * p0, g1 * p1, g2 * p2, g3 * p3)
        tl.store(GX + xo, gx.to(tl.bfloat16), mask=mask)
        gr0 = _fold4(g0 * c00, g1 * c01, g2 * c02, g3 * c03)
        gr1 = _fold4(g0 * c10, g1 * c11, g2 * c12, g3 * c13)
        gr2 = _fold4(g0 * c20, g1 * c21, g2 * c22, g3 * c23)
        gr3 = _fold4(g0 * c30, g1 * c31, g2 * c32, g3 * c33)
        tl.store(GRES + ro, gr0.to(tl.bfloat16), mask=mask)
        tl.store(GRES + ro + D, gr1.to(tl.bfloat16), mask=mask)
        tl.store(GRES + ro + 2 * D, gr2.to(tl.bfloat16), mask=mask)
        tl.store(GRES + ro + 3 * D, gr3.to(tl.bfloat16), mask=mask)
        # Masked columns add +0, which leaves an accumulator (never -0) as is.
        if SUM_POST:
            ap0 += g0 * x
            ap1 += g1 * x
            ap2 += g2 * x
            ap3 += g3 * x
        a00 += g0 * r0
        a01 += g1 * r0
        a02 += g2 * r0
        a03 += g3 * r0
        a10 += g0 * r1
        a11 += g1 * r1
        a12 += g2 * r1
        a13 += g3 * r1
        a20 += g0 * r2
        a21 += g1 * r2
        a22 += g2 * r2
        a23 += g3 * r2
        a30 += g0 * r3
        a31 += g1 * r3
        a32 += g2 * r3
        a33 += g3 * r3
    if SUM_POST:
        tl.store(GPOST + rows * 4, _row_sum(ap0, BT, 32), mask=rmask)
        tl.store(GPOST + rows * 4 + 1, _row_sum(ap1, BT, 32), mask=rmask)
        tl.store(GPOST + rows * 4 + 2, _row_sum(ap2, BT, 32), mask=rmask)
        tl.store(GPOST + rows * 4 + 3, _row_sum(ap3, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16, _row_sum(a00, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 1, _row_sum(a01, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 2, _row_sum(a02, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 3, _row_sum(a03, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 4, _row_sum(a10, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 5, _row_sum(a11, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 6, _row_sum(a12, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 7, _row_sum(a13, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 8, _row_sum(a20, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 9, _row_sum(a21, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 10, _row_sum(a22, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 11, _row_sum(a23, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 12, _row_sum(a30, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 13, _row_sum(a31, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 14, _row_sum(a32, BT, 32), mask=rmask)
    tl.store(GCOMB + rows * 16 + 15, _row_sum(a33, BT, 32), mask=rmask)


@TritonLauncher
@triton.jit
def _post_grad_kernel(G, X, GPOST, D: tl.constexpr, LANES: tl.constexpr):
    # post's gradient for one token (program), rows (t, j), with LANES lanes:
    # the backward kernel's 32-lane sums are ATen's from 16 rows (4 tokens) on.
    t = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, 4)
    c = tl.arange(0, 4 * LANES)
    acc = tl.zeros([4, 4 * LANES], tl.float32)
    for k in range(tl.cdiv(D, 4 * LANES)):
        cols = k * (4 * LANES) + c
        cmask = cols < D
        x = tl.load(X + t * D + cols, mask=cmask, other=0.0).to(tl.float32)
        g = tl.load(
            G + t * (4 * D) + j[:, None] * D + cols[None, :],
            mask=cmask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += g * x[None, :]
    tl.store(GPOST + t * 4 + j, _row_sum(acc, 4, LANES))


def covers(x_TD, residual_TMD, post_TM, comb_TMM) -> bool:
    """Whether these kernels take the inputs: contiguous CUDA bf16 ``x_TD``
    [T, D] and ``residual_TMD`` [T, 4, D], fp32 ``post_TM`` [T, 4] and
    ``comb_TMM`` [T, 4, 4], with T >= 1 and D a multiple of 4 from 128 to 8064.
    There ATen's fp32 sums over D load 4-element vectors and give each row 32
    to 128 lanes of one warp-unsplit block."""
    if not (
        all(t.is_cuda for t in (x_TD, residual_TMD, post_TM, comb_TMM))
        and x_TD.dim() == 2
        and x_TD.dtype == torch.bfloat16
        and residual_TMD.dtype == torch.bfloat16
        and post_TM.dtype == torch.float32
        and comb_TMM.dtype == torch.float32
    ):
        return False
    t, d = x_TD.shape
    return (
        t >= 1
        and d % 4 == 0
        and MIN_D <= d <= MAX_D
        and residual_TMD.shape == (t, M, d)
        and post_TM.shape == (t, M)
        and comb_TMM.shape == (t, M, M)
        and x_TD.is_contiguous()
        and residual_TMD.is_contiguous()
        and post_TM.is_contiguous()
        and comb_TMM.is_contiguous()
    )


def forward(x_TD, residual_TMD, post_TM, comb_TMM):
    """``post * x + sum_i comb[:, i] * residual[:, i]``, bf16 ``[T, 4, D]``."""
    t, d = x_TD.shape
    out = torch.empty_like(residual_TMD)
    grid = (cdiv(t, _FORWARD_ROWS), cdiv(d, _FORWARD_COLUMNS))
    _forward_kernel[grid](
        x_TD,
        residual_TMD,
        post_TM,
        comb_TMM,
        out,
        t,
        D=d,
        BR=_FORWARD_ROWS,
        CB=_FORWARD_COLUMNS,
        num_warps=4,
        **_OPTIONS,
    )
    return out


def backward(grad_TMD, x_TD, residual_TMD, post_TM, comb_TMM):
    """``(grad_x, grad_residual, grad_post, grad_comb)`` for ``forward``'s
    output gradient ``grad_TMD`` (contiguous bf16)."""
    t, d = x_TD.shape
    grad_x = torch.empty_like(x_TD)
    grad_residual = torch.empty_like(residual_TMD)
    grad_post = torch.empty_like(post_TM)
    grad_comb = torch.empty_like(comb_TMM)
    post_lanes = _lanes(t * M, d)
    _backward_kernel[(cdiv(t, _BACKWARD_TOKENS),)](
        grad_TMD,
        x_TD,
        residual_TMD,
        post_TM,
        comb_TMM,
        grad_x,
        grad_residual,
        grad_post,
        grad_comb,
        t,
        D=d,
        SUM_POST=post_lanes == 32,
        BT=_BACKWARD_TOKENS,
        STAGES=_BACKWARD_STAGES,
        num_warps=_BACKWARD_WARPS,
        **_OPTIONS,
    )
    if post_lanes != 32:
        _post_grad_kernel[(t,)](
            grad_TMD, x_TD, grad_post, D=d, LANES=post_lanes, num_warps=4, **_OPTIONS
        )
    return grad_x, grad_residual, grad_post, grad_comb
