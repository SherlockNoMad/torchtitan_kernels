# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``flux_gated_residual`` that match its native reference
bit for bit on the validated environment below.

Native (eager) computes ``x + gate * y`` with a bf16 mul, then a bf16 add.
Its backward passes the output gradient ``g`` on as ``x``'s gradient, writes
``bf16(g * gate)`` for ``y`` and, for ``gate``, sums the bf16 products
``g * y`` over L (the mul's ``sum_to_size``): ATen's reduction over dim 1 of
a contiguous ``[B, L, D]``, which it runs as its sum over dim 0 of an
``[L, B * D]``. These kernels:

- forward: one pass, ``out = bf16(x + bf16(gate * y))``;
- backward: one pass per image and column block that visits the image's rows
  in ATen's order (``kernels/triton/column_sum_order.py``, its configuration
  ``column_sum_config(L, B * D)``), writes ``y``'s gradient for them and adds
  the products. With one CTA per sum (fewer than 1021 tokens per image, every
  Flux call site) it writes the gate's gradient; with several it writes their
  partials, and the module's ``combine`` adds them.

A bf16 product is exact in fp32, so rounding it once gives eager's bits; no
fma contraction anywhere.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. The sums' order belongs to ATen's reduction
and the GPU's SM count; other torch builds or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
    warp_tree,
)

# Launch shapes, tuned on GB300; they don't change the bits.
_FORWARD_ROWS = 8
_FORWARD_COLUMNS = 512
_FORWARD_WARPS = 8
_BACKWARD_COLUMNS = 64
# Steps of 4 * BH rows each backward loop step loads before it writes: with
# fewer, the few images of a small batch don't keep enough loads in flight.
_BACKWARD_UNROLL = 8
_BACKWARD_WARPS = 4
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@TritonLauncher
@triton.jit
def _forward_kernel(
    X,
    Y,
    GATE,
    OUT,
    L,
    x_strides,
    y_strides,
    gate_stride,
    D: tl.constexpr,
    BR: tl.constexpr,
    CB: tl.constexpr,
):
    # program p: column block p % NC of row block (p // NC) % NR of image
    # p // (NC * NR)
    NC: tl.constexpr = (D + CB - 1) // CB
    p = tl.program_id(0)
    num_row_blocks = tl.cdiv(L, BR)
    b = (p // NC // num_row_blocks).to(tl.int64)
    rows = ((p // NC) % num_row_blocks) * BR + tl.arange(0, BR)
    cols = (p % NC) * CB + tl.arange(0, CB)
    cmask = cols < D
    mask = (rows < L)[:, None] & cmask[None, :]
    rows = rows.to(tl.int64)
    x = tl.load(
        X + b * x_strides[0] + rows[:, None] * x_strides[1] + cols[None, :],
        mask=mask,
        other=0.0,
    )
    y = tl.load(
        Y + b * y_strides[0] + rows[:, None] * y_strides[1] + cols[None, :],
        mask=mask,
        other=0.0,
    )
    gate = tl.load(GATE + b * gate_stride + cols, mask=cmask, other=0.0)
    gy = (gate.to(tl.float32)[None, :] * y.to(tl.float32)).to(tl.bfloat16)
    out = x.to(tl.float32) + gy.to(tl.float32)
    tl.store(
        OUT + (b * L + rows[:, None]) * D + cols[None, :],
        out.to(tl.bfloat16),
        mask=mask,
    )


@triton.jit
def _load(G, Y, rows, L, g_strides, y_strides, cols, cmask):
    # g and y at the image's rows (fp32; masked rows load +0).
    mask = (rows < L)[:, None] & cmask[None, :]
    rows = rows.to(tl.int64)[:, None]
    g = tl.load(G + rows * g_strides[1] + cols[None, :], mask=mask, other=0.0)
    y = tl.load(Y + rows * y_strides[1] + cols[None, :], mask=mask, other=0.0)
    return g.to(tl.float32), y.to(tl.float32)


@triton.jit
def _add(acc, g, y, GRAD_Y, gate, rows, L, cols, cmask, D):
    # Writes y's gradient at the rows _load read g and y at, and adds the bf16
    # products g * y into acc (a masked row's +0 leaves it unchanged).
    mask = (rows < L)[:, None] & cmask[None, :]
    offs = rows.to(tl.int64)[:, None] * D + cols[None, :]
    tl.store(GRAD_Y + offs, (g * gate).to(tl.bfloat16), mask=mask)
    return acc + (g * y).to(tl.bfloat16).to(tl.float32)


@TritonLauncher
@triton.jit
def _backward_kernel(
    G,
    Y,
    GATE,
    GRAD_Y,
    GRAD_GATE,
    PART,
    L,
    stride,
    g_strides,
    y_strides,
    gate_stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    CTAS_IS_ONE: tl.constexpr,
):
    # CTA z of image b's sums over its L rows, for a block of columns: warp y
    # visits rows y + z * BH + (4 j + i) * stride and adds each product into
    # its accumulator i (ATen's column-sum order), acc's row i * BH + y. Each
    # loop step loads UNROLL values of j before it writes any: a load can't
    # move above a store the compiler can't prove disjoint.
    NC: tl.constexpr = (D + CB - 1) // CB
    b = (tl.program_id(0) // NC).to(tl.int64)
    cols = (tl.program_id(0) % NC) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    G += b * g_strides[0]
    Y += b * y_strides[0]
    GRAD_Y += b * L * D
    gate = tl.load(GATE + b * gate_stride + cols, mask=cmask, other=0.0)
    gate = gate.to(tl.float32)[None, :]
    k = tl.arange(0, 4 * BH)
    start = k % BH + z * BH + (k // BH) * stride
    acc = tl.zeros([4 * BH, CB], tl.float32)
    for t in range(0, tl.cdiv(L, 4 * UNROLL * stride)):
        loaded = ()
        for u in tl.static_range(UNROLL):
            rows = start + 4 * (UNROLL * t + u) * stride
            loaded += (_load(G, Y, rows, L, g_strides, y_strides, cols, cmask),)
        for u in tl.static_range(UNROLL):
            rows = start + 4 * (UNROLL * t + u) * stride
            g, y = loaded[u]
            acc = _add(acc, g, y, GRAD_Y, gate, rows, L, cols, cmask, D)
    # Each warp's accumulator i: a sum of acc's rows over i where the others
    # are +0, exact (an accumulator is never -0).
    acc = tl.reshape(acc, [4, BH, CB])
    i = tl.arange(0, 4)[:, None, None]
    a0 = tl.sum(tl.where(i == 0, acc, 0.0), axis=0)
    a1 = tl.sum(tl.where(i == 1, acc, 0.0), axis=0)
    a2 = tl.sum(tl.where(i == 2, acc, 0.0), axis=0)
    a3 = tl.sum(tl.where(i == 3, acc, 0.0), axis=0)
    if CTAS_IS_ONE:
        s = warp_tree(((a0 + a1) + a2) + a3, BH, CB)
        tl.store(GRAD_GATE + b * D + cols, s.to(tl.bfloat16), mask=cmask)
    else:
        part = PART + b * part_strides[0]
        store_partials(part, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


def covers(x_BLD, y_BLD, gate_B1D) -> bool:
    """Whether these kernels take the inputs: bf16 ``x_BLD`` and ``y_BLD``
    ``[B, L, D]`` and ``gate_B1D`` ``[B, 1, D]`` with unit stride along D
    (any other strides), B >= 1, L >= 2, D a multiple of 4 from 512, and an
    image's ``L * D`` at most 2^30 elements."""
    if not (x_BLD.dim() == 3 and gate_B1D.dim() == 3):
        return False
    b, seq_len, d = x_BLD.shape
    return (
        x_BLD.dtype == y_BLD.dtype == gate_B1D.dtype == torch.bfloat16
        and y_BLD.shape == x_BLD.shape
        and gate_B1D.shape == (b, 1, d)
        and b >= 1
        and seq_len >= 2
        and d >= 512
        and d % 4 == 0
        and seq_len * d <= 2**30
        and x_BLD.stride(2) == y_BLD.stride(2) == gate_B1D.stride(2) == 1
    )


def forward(x_BLD, y_BLD, gate_B1D):
    """``x_BLD + gate_B1D * y_BLD``, a contiguous bf16 ``[B, L, D]``."""
    b, seq_len, d = x_BLD.shape
    out = torch.empty(x_BLD.shape, dtype=x_BLD.dtype, device=x_BLD.device)
    grid = (b * cdiv(seq_len, _FORWARD_ROWS) * cdiv(d, _FORWARD_COLUMNS),)
    _forward_kernel[grid](
        x_BLD,
        y_BLD,
        gate_B1D,
        out,
        seq_len,
        x_BLD.stride()[:2],
        y_BLD.stride()[:2],
        gate_B1D.stride(0),
        D=d,
        BR=_FORWARD_ROWS,
        CB=_FORWARD_COLUMNS,
        num_warps=_FORWARD_WARPS,
        **_OPTIONS,
    )
    return out


def backward(grad_BLD, y_BLD, gate_B1D):
    """``(grad_y_BLD, grad_gate_B1D)`` for ``forward``'s output gradient
    ``grad_BLD`` (unit stride along D), both contiguous bf16."""
    b, seq_len, d = y_BLD.shape
    dev = y_BLD.device
    grad_y = torch.empty(y_BLD.shape, dtype=y_BLD.dtype, device=dev)
    grad_gate = torch.empty(gate_B1D.shape, dtype=gate_B1D.dtype, device=dev)
    # ATen splits the images into pieces whose byte offsets fit in 32 bits;
    # each piece's sums have their own configuration.
    for b0, n in row_pieces(b, seq_len * d, element_size=2):
        height, ctas, stride = column_sum_config(seq_len, n * d, dev)
        images = slice(b0, b0 + n)
        # With one CTA per sum the kernel writes the gate's gradient itself.
        part = partials(n, d, height, ctas, dev) if ctas > 1 else None
        _backward_kernel[(n * cdiv(d, _BACKWARD_COLUMNS), ctas)](
            grad_BLD[images],
            y_BLD[images],
            gate_B1D[images],
            grad_y[images],
            grad_gate[images],
            part,
            seq_len,
            stride,
            grad_BLD.stride()[:2],
            y_BLD.stride()[:2],
            gate_B1D.stride(0),
            (0, 0, 0, 0) if part is None else part.stride(),
            D=d,
            BH=height,
            CB=_BACKWARD_COLUMNS,
            UNROLL=_BACKWARD_UNROLL,
            CTAS_IS_ONE=ctas == 1,
            num_warps=_BACKWARD_WARPS,
            **_OPTIONS,
        )
        if ctas > 1:
            combine(part, grad_gate[images].view(n, d), ctas, accumulate=False)
    return grad_y, grad_gate
