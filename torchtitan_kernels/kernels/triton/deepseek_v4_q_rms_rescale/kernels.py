# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``deepseek_v4_q_rms_rescale`` that match its native
reference bit for bit on the validated environment below.

Native, ``q * rsqrt(q.square().mean(-1, keepdim=True) + eps)`` with bf16
``q``, runs five ATen kernels forward, each rounding to bf16: ``pow(q, 2)``,
the mean over D (fp32 accumulators, the sum times ATen's mean factor, rounded
once), ``+ eps``, ``rsqrt`` and the product. Autograd's backward runs, with
``r`` the saved rsqrt and ``g`` the output gradient, again rounding each op
to bf16:

- ``g * q``, then its sum over D (``sum_to_size``, ATen's reduction): ``r``'s
  gradient ``gr``;
- ``rsqrt``'s backward, ``(-0.5 * gr) * pow(r, 3)``, where ``pow(r, 3)``
  rounds after each multiply, ``bf16(bf16(r * r) * r)``;
- ``mean``'s backward, ``/ D`` (a multiply by the fp32 reciprocal);
- ``pow``'s backward, ``that * (2 * q)``;
- ``g * r``, and the sum of the two contributions to ``q``'s gradient.

These kernels run each direction as one pass over a block of rows (a row is
one head's D values): the forward sums bf16(q * q) and writes ``q * r`` and
``r``; the backward sums bf16(g * q) and writes ``q``'s gradient. Each holds
its rows in registers between the sum and the writes.

ATen's sum over the last dim of a contiguous bf16 ``[T * H, D]`` is
``Reduce.cuh``'s with 8-element vectors: ``row_sum_order``'s 16-bit
``config`` gives each row's threads (32 lanes for the models' D = 512 from 16
rows up), and ``lane_chain`` and ``lane_tree`` add a row's values in that
order. The mean's factor is ``row_sum_order.mean_factor``. A tensor whose byte
offsets don't fit in 32 bits is reduced in halves of whole rows, which
doesn't change a row's order.

``rsqrt`` is the same instruction as ATen's: Triton's matches torch.rsqrt on
every bf16 input with denormals kept (``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103),
Triton 3.9.0. Other torch builds can change the reduction's order.
"""

import struct

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher
from torchtitan_kernels.kernels.triton import row_sum_order
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, lane_tree

# Every launch: no multiply and add contracted into an fma, denormals kept.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# Longest head dim these kernels hold in registers (a row of q, and of g in
# the backward, per program row).
MAX_HEAD_DIM = 2048


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@TritonLauncher
@triton.jit
def _forward_kernel(
    Q,
    OUT,
    R,
    ROWS,
    eps,
    factor,
    D: tl.constexpr,
    BM: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
):
    # BM rows. Chunk k is each row's vectors k n .. k n + n - 1 (n = LANES,
    # 8 values each), [BM, 8 n]: one per thread of ATen's row, added in order.
    CHUNK: tl.constexpr = LANES * 8
    NC: tl.constexpr = (D + CHUNK - 1) // CHUNK
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < ROWS
    base = rows[:, None] * D
    acc = tl.zeros([BM, CHUNK], tl.float32)
    xs = ()
    for k in tl.static_range(NC):
        cols = k * CHUNK + tl.arange(0, CHUNK)
        mask = rmask[:, None] & (cols < D)[None, :]
        x = tl.load(Q + base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        xs = xs + (x,)
        acc = acc + _bf16(x * x)
    total = lane_tree(lane_chain(acc, BM, LANES, 8), BM, LANES, WARPS)
    mean = _bf16(total * factor)
    r = tl.math.rsqrt(_bf16(mean + eps)).to(tl.bfloat16)
    tl.store(R + rows, r, mask=rmask)
    rf = r.to(tl.float32)[:, None]
    for k in tl.static_range(NC):
        cols = k * CHUNK + tl.arange(0, CHUNK)
        mask = rmask[:, None] & (cols < D)[None, :]
        tl.store(
            OUT + base + cols[None, :],
            (xs[k] * rf).to(OUT.dtype.element_ty),
            mask=mask,
        )


@TritonLauncher
@triton.jit
def _backward_kernel(
    Q,
    R,
    G,
    GRAD_Q,
    ROWS,
    inv_d,
    D: tl.constexpr,
    BM: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
):
    # BM rows: r's gradient from the sum of bf16(g * q) over the row in
    # ATen's order (chunks as in the forward), then q's gradient.
    CHUNK: tl.constexpr = LANES * 8
    NC: tl.constexpr = (D + CHUNK - 1) // CHUNK
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rows < ROWS
    base = rows[:, None] * D
    acc = tl.zeros([BM, CHUNK], tl.float32)
    qs = ()
    gs = ()
    for k in tl.static_range(NC):
        cols = k * CHUNK + tl.arange(0, CHUNK)
        mask = rmask[:, None] & (cols < D)[None, :]
        q = tl.load(Q + base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        qs = qs + (q,)
        gs = gs + (g,)
        acc = acc + _bf16(g * q)
    total = lane_tree(lane_chain(acc, BM, LANES, 8), BM, LANES, WARPS)
    r = tl.load(R + rows, mask=rmask, other=0.0).to(tl.float32)
    # rsqrt's backward: (-0.5 * gr) * pow(r, 3), pow rounding per multiply.
    r_cubed = _bf16(_bf16(r * r) * r)
    grad_a = _bf16(_bf16(-0.5 * _bf16(total)) * r_cubed)
    # mean's backward: / D, as a multiply by the fp32 reciprocal.
    grad_s = _bf16(grad_a * inv_d)[:, None]
    rf = r[:, None]
    for k in tl.static_range(NC):
        cols = k * CHUNK + tl.arange(0, CHUNK)
        mask = rmask[:, None] & (cols < D)[None, :]
        q = qs[k]
        from_square = _bf16(grad_s * _bf16(2.0 * q))
        from_product = _bf16(gs[k] * rf)
        tl.store(
            GRAD_Q + base + cols[None, :],
            (from_product + from_square).to(GRAD_Q.dtype.element_ty),
            mask=mask,
        )


def covers(q_THD: torch.Tensor) -> bool:
    """Whether these kernels take the input: a contiguous bf16 CUDA
    ``[T, H, D]`` with T, H >= 1 and D a multiple of 8 from 128 to
    ``MAX_HEAD_DIM`` (ATen's sum over D is vectorized and doesn't split a row
    across CTAs)."""
    if (
        not q_THD.is_cuda
        or q_THD.dtype != torch.bfloat16
        or q_THD.dim() != 3
        or not q_THD.is_contiguous()
    ):
        return False
    t, h, d = q_THD.shape
    if t * h < 1 or d > MAX_HEAD_DIM:
        return False
    return row_sum_order.config(t * h, d, element_size=2) is not None


def _launch(rows: int, d: int) -> tuple[int, int, int, int]:
    """``(BM, LANES, WARPS, num_warps)``: ATen's row layout and the launch
    shape (about 4096 values per program on 4 warps; measured on GB300)."""
    lanes, _, warps = row_sum_order.config(rows, d, element_size=2)
    bm = max(1, 4096 // next_power_of_2(d))
    return bm, lanes, warps, 4


def _fp32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def forward(q_THD: torch.Tensor, *, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out_THD, r_TH)``: the rescaled queries, and each head's bf16 rsqrt,
    which ``backward`` takes."""
    t, h, d = q_THD.shape
    rows = t * h
    out = torch.empty_like(q_THD)
    r = torch.empty(t, h, device=q_THD.device, dtype=q_THD.dtype)
    bm, lanes, warps, num_warps = _launch(rows, d)
    _forward_kernel[(cdiv(rows, bm),)](
        q_THD,
        out,
        r,
        rows,
        eps,
        row_sum_order.mean_factor(rows, d),
        D=d,
        BM=bm,
        LANES=lanes,
        WARPS=warps,
        num_warps=num_warps,
        **_OPTIONS,
    )
    return out, r


def backward(
    grad_THD: torch.Tensor, q_THD: torch.Tensor, r_TH: torch.Tensor
) -> torch.Tensor:
    """``q``'s gradient from the output's gradient (contiguous)."""
    t, h, d = q_THD.shape
    rows = t * h
    grad_q = torch.empty_like(q_THD)
    bm, lanes, warps, num_warps = _launch(rows, d)
    _backward_kernel[(cdiv(rows, bm),)](
        q_THD,
        r_TH,
        grad_THD,
        grad_q,
        rows,
        _fp32(_fp32(1.0) / _fp32(d)),
        D=d,
        BM=bm,
        LANES=lanes,
        WARPS=warps,
        num_warps=num_warps,
        **_OPTIONS,
    )
    return grad_q
