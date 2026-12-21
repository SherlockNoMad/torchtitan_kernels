# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``muse_spark_attention_output`` that match its native
reference bit for bit on the validated environment below.

Native (eager) runs, per head of ``output_TNH`` (``R = T * N`` rows of ``H``):
a copy if the input isn't token-major contiguous, torch's native CuTe-DSL
RMSNorm without a weight (torch._native), ``sigmoid(gate)`` and the gating
multiply as bf16 elementwise kernels. Its backward runs autograd's multiply
backward (``grad * sig`` and ``grad * normed``), ``sigmoid_backward`` and the
RMSNorm's input gradient. These kernels do all of it in one pass per
direction, rounding where native's kernels round:

- RMSNorm (each head a row of ``H``) in the fused kernel's order
  (``kernels/triton/rmsnorm_order.py``, 8 bf16 per vector): forward
  ``normed = bf16(x * rstd)``; backward, the fma chain over
  ``(x * rstd, dy)``, ``mean = div.rn(s, H)``,
  ``dx = bf16(fma(-(x * rstd), mean, dy) * rstd)``.
- ``sig`` is ATen's bf16 sigmoid, ``bf16(1 / (1 + expf(-gate)))`` in fp32 with
  CUDA's accurate ``expf`` and IEEE division. These kernels use Triton's fast
  ``exp`` and division instead, which give the same bf16 for every bf16 gate
  value on the target (all 65536 checked); ``out = bf16(normed * sig)``.
- Backward: ``grad_normed = bf16(grad * sig)``, ``grad_sig = bf16(grad *
  normed)``, and ATen's ``sigmoid_backward``,
  ``bf16((grad_sig * (1 - sig)) * sig)`` in fp32 (measured: it rounds once).

``rstd`` is saved for the backward, which recomputes ``normed`` and ``sig``
from the inputs (the same bits as the forward's).

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103), Triton 3.9.0. The norm's order is a property of
torch's native kernels and the compiler they are built with; other torch
builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
)

_VEC = 8  # bf16 elements per 16-byte vector
_MAX_HEAD_DIM = 16384


@triton.jit
def _sigmoid(gate):
    # ATen's bf16 sigmoid, 1 / (1 + expf(-g)) in fp32 with IEEE division,
    # here with Triton's fast exp and division: the same bf16 for every one
    # of the 65536 bf16 inputs on the target (checked exhaustively), at a
    # fraction of the instructions.
    g = gate.to(tl.float32)
    return (1.0 / (1.0 + tl.exp(-g))).to(tl.bfloat16)


@triton.jit
def _x_offsets(rows, col, N, stride_t, stride_n):
    # row r = t * N + n of output_TNH, whose H elements are contiguous
    t = rows // N
    n = rows - t * N
    return (t * stride_t + n * stride_n)[:, None, None] + col


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    GATE,
    OUT,
    RSTD,
    eps,
    R,
    N,
    stride_t,
    stride_n,
    H: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    GATED: tl.constexpr,
    TOKEN_MAJOR: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < R
    lane = tl.arange(0, L)
    e = tl.arange(0, 8)
    s = tl.zeros([BM, L], tl.float32)
    blocks = ()
    sigs = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < H)
        offs = rows[:, None, None] * H + col
        if TOKEN_MAJOR:
            x_offs = offs
        else:
            x_offs = _x_offsets(rows, col, N, stride_t, stride_n)
        x = tl.load(X + x_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if GATED:
            # Loaded with x, so both are in flight before the row sum.
            gate = tl.load(
                GATE + offs, mask=mask, other=0.0, eviction_policy="evict_first"
            )
            sigs = sigs + (_sigmoid(gate),)
        blocks = blocks + (x,)
        s = fma_chain(x, x, s, BM, L, 8)
    total = row_sum(s, BM, L)
    rstd = rsqrt_approx_ftz(tl.math.div_rn(total, tl.full([BM], H, tl.float32)) + eps)
    tl.store(RSTD + rows, rstd, mask=row_mask)
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < H)
        offs = rows[:, None, None] * H + col
        out = (blocks[k] * rstd[:, None, None]).to(tl.bfloat16)
        if GATED:
            out = (out.to(tl.float32) * sigs[k].to(tl.float32)).to(tl.bfloat16)
        tl.store(OUT + offs, out.to(OUT.dtype.element_ty), mask=mask)


@TritonLauncher
@triton.jit
def _backward_kernel(
    GRAD,
    X,
    GATE,
    RSTD,
    GRAD_X,
    GRAD_GATE,
    R,
    N,
    stride_t,
    stride_n,
    H: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    GATED: tl.constexpr,
    TOKEN_MAJOR: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < R
    rstd = tl.load(RSTD + rows, mask=row_mask, other=0.0)
    r3 = rstd[:, None, None]
    lane = tl.arange(0, L)
    e = tl.arange(0, 8)
    s = tl.zeros([BM, L], tl.float32)
    xhs = ()
    dys = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < H)
        offs = rows[:, None, None] * H + col
        if TOKEN_MAJOR:
            x_offs = offs
        else:
            x_offs = _x_offsets(rows, col, N, stride_t, stride_n)
        x = tl.load(X + x_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        xh = x * r3
        grad = tl.load(
            GRAD + offs, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        if GATED:
            gate = tl.load(
                GATE + offs, mask=mask, other=0.0, eviction_policy="evict_first"
            )
            sig = _sigmoid(gate).to(tl.float32)
            normed = xh.to(tl.bfloat16).to(tl.float32)
            dy = (grad * sig).to(tl.bfloat16).to(tl.float32)
            grad_sig = (grad * normed).to(tl.bfloat16).to(tl.float32)
            grad_gate = (grad_sig * (1.0 - sig)) * sig
            tl.store(
                GRAD_GATE + offs, grad_gate.to(GRAD_GATE.dtype.element_ty), mask=mask
            )
        else:
            dy = grad
        xhs = xhs + (xh,)
        dys = dys + (dy,)
        s = fma_chain(xh, dy, s, BM, L, 8)
    mean = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], H, tl.float32))[
        :, None, None
    ]
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < H)
        grad_x = tl.fma(-xhs[k], mean, dys[k]) * r3
        tl.store(
            GRAD_X + rows[:, None, None] * H + col,
            grad_x.to(GRAD_X.dtype.element_ty),
            mask=mask,
        )


def covers(output_TNH: torch.Tensor, output_gate_TO: torch.Tensor | None) -> bool:
    """Whether these kernels take the inputs: bf16 output_TNH [T, N, H] with
    T, N >= 1 and each head contiguous, H a multiple of 8 up to
    _MAX_HEAD_DIM, 16-byte aligned if contiguous (native's RMSNorm takes
    another path otherwise), and a contiguous bf16 gate [T, N * H] or None."""
    if output_TNH.dtype != torch.bfloat16 or output_TNH.dim() != 3:
        return False
    t, n, h = output_TNH.shape
    return (
        h % _VEC == 0
        and h <= _MAX_HEAD_DIM
        and output_TNH.stride(2) == 1
        and t >= 1
        and n >= 1
        and not (output_TNH.is_contiguous() and output_TNH.storage_offset() % _VEC)
        and (
            output_gate_TO is None
            or (
                output_gate_TO.dtype == torch.bfloat16
                and output_gate_TO.shape == (t, n * h)
                and output_gate_TO.is_contiguous()
            )
        )
    )


def _launch(lanes: int, lanes_per_program: int, lanes_per_warp: int) -> tuple[int, int]:
    # Launch shape only (the arithmetic order doesn't depend on it): rows per
    # program and warps, tuned at H = 64 on GB300 (forward 16 rows in two
    # warps, backward 8 rows in two).
    bm = max(1, lanes_per_program // lanes)
    return bm, max(1, bm * lanes // lanes_per_warp)


def forward(
    output_TNH: torch.Tensor,
    output_gate_TO: torch.Tensor | None,
    *,
    norm_eps: float,
    rows_per_program: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out_TO, rstd_R)``: the gated, flattened per-head RMSNorm and the
    per-head rstd (``R = T * N``) that ``backward`` takes."""
    t, n, h = output_TNH.shape
    out = torch.empty(t, n * h, device=output_TNH.device, dtype=torch.bfloat16)
    rstd = torch.empty(t * n, device=output_TNH.device, dtype=torch.float32)
    lanes = forward_lanes(h)
    bm, warps = _launch(lanes, 128, 64)
    bm = rows_per_program or bm
    gated = output_gate_TO is not None
    _forward_kernel[(cdiv(t * n, bm),)](
        output_TNH,
        output_gate_TO if gated else out,
        out,
        rstd,
        norm_eps,
        t * n,
        n,
        output_TNH.stride(0),
        output_TNH.stride(1),
        H=h,
        L=lanes,
        K=cdiv(h, _VEC * lanes),
        BM=bm,
        GATED=gated,
        TOKEN_MAJOR=output_TNH.is_contiguous(),
        num_warps=num_warps or warps,
        enable_fp_fusion=False,
    )
    return out, rstd


def backward(
    grad_TO: torch.Tensor,
    output_TNH: torch.Tensor,
    output_gate_TO: torch.Tensor | None,
    rstd_R: torch.Tensor,
    *,
    rows_per_program: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(grad_output_TNH, grad_gate_TO)``; the second is None ungated."""
    t, n, h = output_TNH.shape
    grad_x = torch.empty(t, n, h, device=output_TNH.device, dtype=torch.bfloat16)
    gated = output_gate_TO is not None
    grad_gate = torch.empty_like(output_gate_TO) if gated else None
    lanes = backward_lanes(h, 2)
    bm, warps = _launch(lanes, 64, 32)
    bm = rows_per_program or bm
    _backward_kernel[(cdiv(t * n, bm),)](
        grad_TO,
        output_TNH,
        output_gate_TO if gated else grad_x,
        rstd_R,
        grad_x,
        grad_gate if gated else grad_x,
        t * n,
        n,
        output_TNH.stride(0),
        output_TNH.stride(1),
        H=h,
        L=lanes,
        K=cdiv(h, _VEC * lanes),
        BM=bm,
        GATED=gated,
        TOKEN_MAJOR=output_TNH.is_contiguous(),
        num_warps=num_warps or warps,
        enable_fp_fusion=False,
    )
    return grad_x, grad_gate
