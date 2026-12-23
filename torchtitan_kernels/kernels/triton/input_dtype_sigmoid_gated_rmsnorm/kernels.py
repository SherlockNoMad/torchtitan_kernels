# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``input_dtype_sigmoid_gated_rmsnorm`` that match its
native reference bit for bit on the validated environment below.

Native (eager) casts ``x`` to fp32, runs torch's native CuTe-DSL RMSNorm
(torch._native) on the fp32 rows without a weight, rounds the result to bf16,
multiplies by the bf16 weight (rounding again), multiplies by ATen's fp32
sigmoid of the gate and casts back to bf16. In backward it runs ATen's
elementwise gradients of the casts, the products and the sigmoid, the weight
gradient as ATen's sum over rows of a bf16 product, and that RMSNorm's input
gradient. These kernels do the whole forward in one pass and the backward in
one pass plus the weight gradient's final sum, with every rounding native
makes:

- RMSNorm rows of V = 128 fp32, in the fused kernel's order
  (``kernels/triton/rmsnorm_order.py``): 16-byte vectors (4 fp32), 16 lanes
  per row; lane ``c`` holds vectors ``c`` and ``c + 16`` (columns ``4 c + e``
  and ``64 + 4 c + e``), adds an fp32 fma chain over them, and the lanes
  combine by halving tree. ``rstd = rsqrt.approx.ftz(div.rn(s, V) + eps)``;
  ``y = x * rstd``.
- ``nb = bf16(y)``, ``nbw = bf16(nb * w)``; ATen's sigmoid
  ``s = 1 / (1 + exp(-g))`` with CUDA's ``expf`` and IEEE division;
  ``out = bf16(nbw * s)``.
- Backward: ``grad_gate = bf16((dy * nbw * (1 - s)) * s)`` (ATen's sigmoid
  backward of the product's gradient); ``d_nbw = bf16(dy * s)``;
  ``dn = bf16(d_nbw * w)``; the norm's input gradient over the same lanes,
  ``s = fma(x * rstd, dn, s)``, ``mean = div.rn(s, V)``,
  ``grad_x = bf16(fma(-(x * rstd), mean, dn) * rstd)`` (the norm folds that
  multiply into the subtraction when it has no weight).
- The weight gradient sums the bf16 product ``bf16(d_nbw * nb)`` over the
  M = T * H rows in the order of ATen's CUDA sum (Reduce.cuh, as
  ``kernels/triton/column_sum_order.py`` spells it out), which native's
  autograd runs on that product, without writing it. ATen's sum of a
  contiguous [M, 128] over M gives each thread 4 adjacent columns:
  - With M >= 64 its block's 4 warps split the rows (Y = 4), else one thread
    adds them all (Y = 1). With Y = 4 and ceil(M / 4) >= 256 values per
    thread, C = clamp(SMs * maxThreadsPerSM / 128, ceil(M / 1024),
    ceil(M / 64)) blocks split them too; else C = 1.
  - Warp y of block c adds rows (c + k C) Y + y, k = 0, 1, ..., the k-th into
    accumulator k % 4 (each from +0), then ((a0 + a1) + a2) + a3.
  - A block's warps fold by halving offsets, (t0 + t2) + (t1 + t3). With
    C > 1, warp y' then adds blocks y', y' + 4, ... from +0, in order, and
    those fold the same way.
  - Past 2^23 rows (32-bit indexing) the rows halve recursively, first half
    floor(M / 2); each part sums as above, and the parts add in fp32 in row
    order.
  ``grad_weight`` is the result cast to bf16.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    row_pieces,
)
from torchtitan_kernels.kernels.triton.exact_div import sigmoid_gate_bf16, sigmoid_rn
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    forward_lanes,
    rsqrt_approx_ftz,
    split4,
    vector_width,
)

V = 128  # the head dim every model normalizes (MODEL_DIMS)
_VEC = tl.constexpr(vector_width(4))  # fp32 elements per 16-byte vector
_LANES = tl.constexpr(forward_lanes(V))
# The backward's lanes are the forward's at this width: one row layout.
assert backward_lanes(V, 4) == forward_lanes(V)


@triton.jit
def _over_v(s):
    # div.rn(s, 128): 128 = 2**7, so this multiply rounds the same exact
    # quotient (subnormal, infinite and NaN included)
    return s * 0.0078125


@triton.jit
def _half_cols():
    # [16, 4]: lane c's vector in one half of a row, columns 4 c + e
    return tl.arange(0, _LANES)[:, None] * _VEC + tl.arange(0, _VEC)[None, :]


@triton.jit
def _chain(a, b, s, BM: tl.constexpr):
    # s = fma(a_e, b_e, s) over a lane's 4 elements of one half, in order
    a0, a1, a2, a3 = split4(a, BM, _LANES)
    b0, b1, b2, b3 = split4(b, BM, _LANES)
    s = tl.fma(a0, b0, s)
    s = tl.fma(a1, b1, s)
    s = tl.fma(a2, b2, s)
    return tl.fma(a3, b3, s)


@triton.jit
def _row_dot2(a0, a1, b0, b1, BM: tl.constexpr):
    # The row's sum of a * b in the fused RMSNorm's order, from its halves
    # ([BM, 16, 4] each, lane c holding columns 4 c + e and 64 + 4 c + e): each
    # lane's chain over its two vectors, then the 16 lanes' halving tree, which
    # is tl.sum's butterfly over one value per lane.
    s = _chain(a0, b0, tl.zeros([BM, _LANES], tl.float32), BM)
    s = _chain(a1, b1, s, BM)
    return tl.sum(s, axis=1)


@triton.jit
def _pair_cols():
    # [16, 2]: lane c's bf16 pairs in one half of a row, int32 index 2 c + j
    # (columns 4 c + 2 j and 4 c + 2 j + 1)
    return tl.arange(0, _LANES)[:, None] * 2 + tl.arange(0, 2)[None, :]


@triton.jit
def _unpack(p):
    # int32 holding two bf16 -> (low, high) as fp32
    return (p << 16).to(tl.float32, bitcast=True), (p & -65536).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _chain_pairs(lo, hi, s):
    # s = fma(a, a, s) over a lane's 4 columns of one half, in column order
    lo0, lo1 = tl.split(lo)
    hi0, hi1 = tl.split(hi)
    s = tl.fma(lo0, lo0, s)
    s = tl.fma(hi0, hi0, s)
    s = tl.fma(lo1, lo1, s)
    return tl.fma(hi1, hi1, s)


@triton.jit
def _pack(lo, hi):
    # (lo, hi) fp32 -> int32 holding bf16(lo) (low half) and bf16(hi)
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [lo, hi], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _bf16x2_mul(a, b):
    # bf16 pairs a * b, each rounded to bf16 (round to nearest even)
    return tl.inline_asm_elementwise(
        "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _forward_kernel(X, G, W, OUT, RSTD, eps, M, BM: tl.constexpr):
    # Rows of 64 int32 (bf16 pairs); lane c holds pairs 2 c + j of each half.
    N: tl.constexpr = 128
    P: tl.constexpr = N // 2
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < M
    pc = _pair_cols()
    m3 = rmask[:, None, None]
    offs = rows[:, None, None] * P + pc[None, :, :]
    X2 = X.to(tl.pointer_type(tl.int32))
    G2 = G.to(tl.pointer_type(tl.int32))
    O2 = OUT.to(tl.pointer_type(tl.int32))
    xa = tl.load(X2 + offs, mask=m3, other=0)
    xb = tl.load(X2 + offs + P // 2, mask=m3, other=0)
    ga = tl.load(G2 + offs, mask=m3, other=0)
    gb = tl.load(G2 + offs + P // 2, mask=m3, other=0)
    xal, xah = _unpack(xa)
    xbl, xbh = _unpack(xb)
    s = _chain_pairs(xal, xah, tl.zeros([BM, _LANES], tl.float32))
    s = _chain_pairs(xbl, xbh, s)
    rstd = rsqrt_approx_ftz(
        tl.math.div_rn(tl.sum(s, axis=1), tl.full([BM], N, tl.float32)) + eps
    )
    tl.store(RSTD + rows, rstd, mask=rmask)
    r3 = rstd[:, None, None]
    wc = (2 * pc)[None, :, :]
    # nb = bf16(x * rstd), nbw = bf16(nb * w): -nbw from -w (rounding is
    # symmetric); out = bf16(nbw * sigmoid(g)) (exact_div)
    # -w as bf16 pairs (both sign bits flipped); bf16 x bf16 products are
    # exact in fp32, so mul.rn.bf16x2 rounds them once, like bf16(nb * w)
    W2 = W.to(tl.pointer_type(tl.int32))
    nwa = tl.load(W2 + pc)[None, :, :] ^ -2147450880
    nwb = tl.load(W2 + pc + P // 2)[None, :, :] ^ -2147450880
    nal, nah = _unpack(_bf16x2_mul(_pack(xal * r3, xah * r3), nwa))
    nbl, nbh = _unpack(_bf16x2_mul(_pack(xbl * r3, xbh * r3), nwb))
    oa, ob = sigmoid_gate_bf16(nal, nah, ga, nbl, nbh, gb)
    tl.store(O2 + offs, oa, mask=m3)
    tl.store(O2 + offs + P // 2, ob, mask=m3)


@triton.jit
def _bwd_half(x, g, dy, r3, w, m3):
    # one half of the rows: (xh, dn, grad_gate, the weight gradient's term)
    xh = x * r3
    s = sigmoid_rn(g)
    nb = xh.to(tl.bfloat16).to(tl.float32)
    nbw = (nb * w).to(tl.bfloat16).to(tl.float32)
    grad_gate = ((dy * nbw) * (1.0 - s)) * s
    d_nbw = (dy * s).to(tl.bfloat16).to(tl.float32)
    term = tl.where(m3, (d_nbw * nb).to(tl.bfloat16).to(tl.float32), 0.0)
    dn = (d_nbw * w).to(tl.bfloat16).to(tl.float32)
    return xh, dn, grad_gate, term


@triton.jit
def _block_fold(acc, Y: tl.constexpr):
    # acc: [4 Y, 64], row i Y + y holding warp y's accumulator i -> [64]: each
    # warp's ((a0 + a1) + a2) + a3, then the block's warps by halving offsets,
    # (t0 + t2) + (t1 + t3).
    u = tl.permute(tl.reshape(acc, [2, 2, Y, 64]), (2, 3, 0, 1))  # [Y, 64, i // 2, i % 2]
    even, odd = tl.split(u)
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    t = ((a0 + a1) + a2) + a3  # [Y, 64]
    if Y == 1:
        return tl.reshape(t, [64])
    else:
        tl.static_assert(Y == 4)
        v = tl.permute(tl.reshape(t, [2, 2, 64]), (2, 0, 1))  # [64, y // 2, y % 2]
        lo, hi = tl.split(v)
        t0, t2 = tl.split(lo)
        t1, t3 = tl.split(hi)
        return (t0 + t2) + (t1 + t3)


@triton.jit
def _backward_kernel(X, G, W, DY, RSTD, DX, DG, PART, M, CU, C, Y: tl.constexpr):
    # Program c: ATen's block c in the weight gradient's column sum (module
    # docstring). Its warp y adds rows (c + k C) Y + y, the k-th into
    # accumulator k % 4: row (k % 4) Y + y of each [4 Y, 16, 4] half here.
    N: tl.constexpr = 128
    BM: tl.constexpr = 4 * Y
    c = tl.program_id(0)
    r = tl.arange(0, BM)
    cols = _half_cols()[None, :, :]
    z = tl.zeros([BM, _LANES, _VEC], tl.float32)
    w0 = tl.load(W + cols).to(tl.float32) + z
    w1 = tl.load(W + cols + N // 2).to(tl.float32) + z
    acc0 = z
    acc1 = z
    # Plain range: a pipelined tl.range loads through shared memory into
    # layouts that can split a row's 16 lanes across warps, and tl.sum's tree
    # then isn't the halving tree.
    for k0 in range(c, tl.cdiv(M, Y), 4 * C):
        rows = ((k0 + (r // Y) * C) * Y + r % Y).to(tl.int64)
        rmask = rows < M
        m3 = rmask[:, None, None]
        offs = rows[:, None, None] * N + cols
        x0 = tl.load(X + offs, mask=m3, other=0.0).to(tl.float32)
        x1 = tl.load(X + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
        g0 = tl.load(G + offs, mask=m3, other=0.0).to(tl.float32)
        g1 = tl.load(G + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
        dy0 = tl.load(DY + offs, mask=m3, other=0.0).to(tl.float32)
        dy1 = tl.load(DY + offs + N // 2, mask=m3, other=0.0).to(tl.float32)
        r3 = tl.load(RSTD + rows, mask=rmask, other=0.0)[:, None, None]
        xh0, dn0, gg0, t0 = _bwd_half(x0, g0, dy0, r3, w0, m3)
        xh1, dn1, gg1, t1 = _bwd_half(x1, g1, dy1, r3, w1, m3)
        tl.store(DG + offs, gg0.to(DG.dtype.element_ty), mask=m3)
        tl.store(DG + offs + N // 2, gg1.to(DG.dtype.element_ty), mask=m3)
        acc0 += t0
        acc1 += t1
        mean = _over_v(_row_dot2(xh0, xh1, dn0, dn1, BM))
        m3d = mean[:, None, None]
        tl.store(DX + offs, (tl.fma(-xh0, m3d, dn0) * r3).to(DX.dtype.element_ty), mask=m3)
        tl.store(
            DX + offs + N // 2,
            (tl.fma(-xh1, m3d, dn1) * r3).to(DX.dtype.element_ty),
            mask=m3,
        )
    # PART [128, 4, CU]: column n's blocks c = 4 u + y' at (n, y', u)
    cc = tl.arange(0, N // 2)
    base = PART + (c % 4) * CU + c // 4
    tl.store(base + cc * 4 * CU, _block_fold(tl.reshape(acc0, [BM, N // 2]), Y))
    tl.store(
        base + (cc + N // 2) * 4 * CU,
        _block_fold(tl.reshape(acc1, [BM, N // 2]), Y),
    )


@triton.jit
def _reduce_blocks_kernel(
    PART, OUT, CU, CB: tl.constexpr, U: tl.constexpr, NS: tl.constexpr
):
    # Columns [CB * pid, CB * (pid + 1)) of the blocks' sums, PART [128, 4,
    # CU] (zero past C): warp y' adds blocks y', y' + 4, ... from +0, then
    # (s0 + s2) + (s1 + s3). With C = 1 that is the one block's sum (+0 adds
    # leave it unchanged). One lane per (column, y'), 4 U blocks an iteration,
    # added in order.
    L: tl.constexpr = 4 * CB
    base = (tl.program_id(0) * L + tl.arange(0, L)) * CU
    s = tl.zeros([L], tl.float32)
    for u0 in tl.range(0, CU, 4 * U, num_stages=NS):
        for u in tl.static_range(U):
            v = tl.load(PART + base[:, None] + (u0 + 4 * u) + tl.arange(0, 4)[None, :])
            even, odd = tl.split(tl.reshape(v, [L, 2, 2]))
            v0, v2 = tl.split(even)
            v1, v3 = tl.split(odd)
            s = (((s + v0) + v1) + v2) + v3
    even, odd = tl.split(tl.reshape(s, [CB, 2, 2]))  # [column, y' // 2]
    s0, s2 = tl.split(even)
    s1, s3 = tl.split(odd)
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    tl.store(OUT + cols, ((s0 + s2) + (s1 + s3)).to(OUT.dtype.element_ty))


# No compiler contraction: every fma above is native's, every other multiply
# and add rounds on its own.
_LAUNCH = dict(enable_fp_fusion=False)
# The block-sum kernel: 4 CB lanes (one warp) per program, 4 U blocks per
# iteration (tuned at 4k and 64k tokens).
_SUM_CB = 4
_SUM_U = 16


def covers(x_THV, gate_THV, weight_V) -> bool:
    """Whether these kernels take the inputs: bf16 x and gate of one shape
    [T, H, 128] with at least one row, x contiguous, and a bf16 weight [128].
    Native's bits for other x layouts aren't checked."""
    return (
        x_THV.dtype == torch.bfloat16
        and gate_THV.dtype == torch.bfloat16
        and weight_V.dtype in (torch.bfloat16,)
        and x_THV.dim() == 3
        and x_THV.shape == gate_THV.shape
        and x_THV.shape[-1] == V
        and tuple(weight_V.shape) == (V,)
        and x_THV.numel() > 0
        and x_THV.is_contiguous()
    )


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t``, or a copy of it if it isn't 4-byte aligned: the forward loads
    bf16 pairs as int32 (a misaligned tensor faulted the kernel)."""
    return t.clone() if t.data_ptr() % 4 else t


def forward(x_THV, gate_THV, weight_V, *, eps):
    """``out_THV`` (bf16) and ``rstd_M`` (fp32, one per row of V)."""
    x_MV = _aligned(x_THV.contiguous()).view(-1, V)
    gate_MV = _aligned(gate_THV.contiguous()).view(-1, V)
    weight_V = _aligned(weight_V.contiguous())
    num_rows = x_MV.shape[0]
    out_MV = torch.empty_like(x_MV)
    rstd_M = torch.empty(num_rows, device=x_MV.device, dtype=torch.float32)
    # Rows don't interact: any block of rows (tuned at 64k tokens).
    block_rows = 16
    _forward_kernel[(triton.cdiv(num_rows, block_rows),)](
        x_MV,
        gate_MV,
        weight_V,
        out_MV,
        rstd_M,
        eps,
        num_rows,
        BM=block_rows,
        num_warps=4,
        **_LAUNCH,
    )
    return out_MV.view(x_THV.shape), rstd_M


def backward(grad_THV, x_THV, gate_THV, weight_V, rstd_M):
    """``x``'s, the gate's and the weight's gradients."""
    x_MV = x_THV.contiguous().view(-1, V)
    gate_MV = gate_THV.contiguous().view(-1, V)
    grad_MV = grad_THV.contiguous().view(-1, V)
    weight_V = weight_V.contiguous()
    num_rows = x_MV.shape[0]
    grad_x_MV = torch.empty_like(x_MV)
    grad_gate_MV = torch.empty_like(x_MV)
    # ATen's sum of the bf16 product over rows (column_sum_order): its row
    # pieces, and per piece its warps and CTAs along the rows.
    segments = row_pieces(num_rows, V, element_size=2)
    grad_weight_V = None
    for row0, rows in segments:
        warps, blocks, _ = column_sum_config(rows, V, x_MV.device)
        # The block-sum kernel's lanes read 4 U blocks of a column's y' at a
        # time; the padding past C is zero.
        cu = triton.cdiv(triton.cdiv(blocks, 4), 4 * _SUM_U) * 4 * _SUM_U
        part = torch.zeros(V, 4, cu, device=x_MV.device, dtype=torch.float32)
        end = row0 + rows
        _backward_kernel[(blocks,)](
            x_MV[row0:end],
            gate_MV[row0:end],
            weight_V,
            grad_MV[row0:end],
            rstd_M[row0:end],
            grad_x_MV[row0:end],
            grad_gate_MV[row0:end],
            part,
            rows,
            cu,
            blocks,
            Y=warps,
            # 2 rows per warp at least: each row's 16 lanes in one warp
            num_warps=8 if warps == 4 else 2,
            **_LAUNCH,
        )
        # One segment: cast to the weight's dtype in the kernel. Several: ATen
        # adds their fp32 sums in row order.
        out_dtype = weight_V.dtype if len(segments) == 1 else torch.float32
        segment_V = torch.empty(V, device=x_MV.device, dtype=out_dtype)
        _reduce_blocks_kernel[(V // _SUM_CB,)](
            part,
            segment_V,
            cu,
            CB=_SUM_CB,
            U=_SUM_U,
            NS=3,
            num_warps=1,
            **_LAUNCH,
        )
        grad_weight_V = (
            segment_V if grad_weight_V is None else grad_weight_V + segment_V
        )
    return (
        grad_x_MV.view(x_THV.shape),
        grad_gate_MV.view(x_THV.shape),
        grad_weight_V.to(weight_V.dtype),
    )
