# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``muse_spark_residual`` that match its native reference
bit for bit on the validated environment below.

Native (eager) computes the gate's coefficients on ``[1, D]`` with fp32 ATen
ops, then ``alpha * stream + beta * fp32(branch)`` with one kernel per op.
Its backward writes ``grad * alpha`` and ``bf16(grad * beta)``, sums the fp32
products ``grad * stream`` and ``grad * fp32(branch)`` over T (the muls'
``sum_to_size``, ATen's reduction over dim 0 of a contiguous fp32 ``[T, D]``),
and runs the coefficients' chain back to the gate. These kernels:

- forward: one pass; each program computes the coefficients of its columns
  and writes ``out = fl(alpha * stream) + fl(beta * branch)``;
- backward: one pass in the column-sum order of
  ``kernels/triton/column_sum_order.py`` that writes both input gradients for
  the rows it visits and sums both products; the module's ``combine`` adds
  the CTAs' sums; a last kernel runs the chain to the gate's gradient.

Every op rounds as native's does (no fma contraction; ``sqrt.rn``,
``div.rn``, libdevice's ``expf``):

- ``s = fp32(gate) * fl(1 / temperature)`` (ATen divides by a scalar with
  its reciprocal), ``beta = 1 / (1 + exp(-s))``,
  ``alpha = sqrt(max(fl(1 / (1 + exp(s))) * fl(1 + beta), eps))``;
- the chain, op by op as eager autograd runs it: ``sqrt``'s
  ``grad / (2 * alpha)``, the clamp's ``where(alpha ** 2 > eps, ., 0)`` (no
  gradient at the bound itself), the mul's two products, each sigmoid's
  ``grad * (1 - y) * y``, the neg, the sums of the two paths into ``beta``
  and ``s``, and the division's ``grad * fl(1 / temperature)``, cast to bf16.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. The column sums' order belongs to ATen's
reduction and the GPU's SM count; other torch builds or GPUs can change it.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher
from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    partials,
    row_pieces,
    store_partials,
)

# Launch shapes, tuned on GB300; they don't change the bits.
_COLUMNS = 128  # columns per backward program
_FORWARD_ROWS = 8  # rows per forward program
_FORWARD_COLUMNS = 256  # columns per forward program
_FORWARD_WARPS = 8
_BACKWARD_WARPS = 4
_OPTIONS = dict(enable_fp_fusion=False)


@triton.jit
def _inv(temperature):
    # ATen divides by a scalar as a multiply by its fp32 reciprocal.
    return tl.math.div_rn(1.0, temperature)


@triton.jit
def _coefficients(GATE, cols, cmask, temperature, eps):
    # native's [1, D] ops, each rounded to fp32
    gate = tl.load(GATE + cols, mask=cmask, other=0.0).to(tl.float32)
    s = gate * _inv(temperature)
    beta = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-s))
    sigmoid_neg = tl.math.div_rn(1.0, 1.0 + libdevice.exp(s))
    one_plus_beta = 1.0 + beta
    alpha_squared = sigmoid_neg * one_plus_beta
    alpha = tl.sqrt_rn(tl.where(alpha_squared < eps, eps, alpha_squared))
    return alpha, beta, sigmoid_neg, one_plus_beta, alpha_squared


@TritonLauncher
@triton.jit
def _forward_kernel(
    STREAM,
    BRANCH,
    GATE,
    OUT,
    T,
    temperature,
    eps,
    D: tl.constexpr,
    BR: tl.constexpr,
    CB: tl.constexpr,
):
    # program p: column block p % cdiv(D, CB) of row block p // cdiv(D, CB)
    p = tl.program_id(0)
    cols = (p % tl.cdiv(D, CB)) * CB + tl.arange(0, CB)
    rows = (p // tl.cdiv(D, CB)).to(tl.int64) * BR + tl.arange(0, BR)
    cmask = cols < D
    mask = (rows < T)[:, None] & cmask[None, :]
    offs = rows[:, None] * D + cols[None, :]
    # the tile's loads first, so they are in flight during the coefficients
    stream = tl.load(STREAM + offs, mask=mask, other=0.0)
    branch = tl.load(BRANCH + offs, mask=mask, other=0.0).to(tl.float32)
    alpha, beta, _, _, _ = _coefficients(GATE, cols, cmask, temperature, eps)
    out = alpha[None, :] * stream + beta[None, :] * branch
    tl.store(OUT + offs, out, mask=mask)


@triton.jit
def _load(GRAD, STREAM, BRANCH, offs, mask):
    grad = tl.load(GRAD + offs, mask=mask, other=0.0)
    stream = tl.load(STREAM + offs, mask=mask, other=0.0)
    branch = tl.load(BRANCH + offs, mask=mask, other=0.0).to(tl.float32)
    return grad, stream, branch


@triton.jit
def _gradients(GRAD_STREAM, GRAD_BRANCH, offs, mask, grad, alpha, beta):
    tl.store(GRAD_STREAM + offs, grad * alpha, mask=mask)
    grad_branch = grad * beta
    tl.store(
        GRAD_BRANCH + offs, grad_branch.to(GRAD_BRANCH.dtype.element_ty), mask=mask
    )


@TritonLauncher
@triton.jit
def _backward_partial_kernel(
    GRAD,
    STREAM,
    BRANCH,
    GATE,
    GRAD_STREAM,
    GRAD_BRANCH,
    PART,
    T,
    stride,
    part_strides,
    temperature,
    eps,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    # CTA z of ATen's column sums of grad * stream and grad * fp32(branch)
    # over T rows: warp y visits rows y + z * BH + (4 j + i) * stride, writes
    # their gradients, and adds each product into its accumulator i. Each
    # step loads its four row tiles before it writes any: a load can't move
    # above a store the compiler can't prove disjoint.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    alpha, beta, _, _, _ = _coefficients(GATE, cols, cmask, temperature, eps)
    alpha = alpha[None, :]
    beta = beta[None, :]
    start = tl.arange(0, BH) + z * BH
    a0 = tl.zeros([BH, CB], tl.float32)
    a1 = tl.zeros([BH, CB], tl.float32)
    a2 = tl.zeros([BH, CB], tl.float32)
    a3 = tl.zeros([BH, CB], tl.float32)
    b0 = tl.zeros([BH, CB], tl.float32)
    b1 = tl.zeros([BH, CB], tl.float32)
    b2 = tl.zeros([BH, CB], tl.float32)
    b3 = tl.zeros([BH, CB], tl.float32)
    for j in range(0, tl.cdiv(T, 4 * stride)):
        r = start + 4 * j * stride
        o0 = r.to(tl.int64)[:, None] * D + cols[None, :]
        o1 = o0 + stride * D
        o2 = o1 + stride * D
        o3 = o2 + stride * D
        m0 = (r < T)[:, None] & cmask[None, :]
        m1 = (r + stride < T)[:, None] & cmask[None, :]
        m2 = (r + 2 * stride < T)[:, None] & cmask[None, :]
        m3 = (r + 3 * stride < T)[:, None] & cmask[None, :]
        g0, s0, x0 = _load(GRAD, STREAM, BRANCH, o0, m0)
        g1, s1, x1 = _load(GRAD, STREAM, BRANCH, o1, m1)
        g2, s2, x2 = _load(GRAD, STREAM, BRANCH, o2, m2)
        g3, s3, x3 = _load(GRAD, STREAM, BRANCH, o3, m3)
        _gradients(GRAD_STREAM, GRAD_BRANCH, o0, m0, g0, alpha, beta)
        _gradients(GRAD_STREAM, GRAD_BRANCH, o1, m1, g1, alpha, beta)
        _gradients(GRAD_STREAM, GRAD_BRANCH, o2, m2, g2, alpha, beta)
        _gradients(GRAD_STREAM, GRAD_BRANCH, o3, m3, g3, alpha, beta)
        # masked rows load 0: +0 products leave an accumulator unchanged
        a0 += g0 * s0
        b0 += g0 * x0
        a1 += g1 * s1
        b1 += g1 * x1
        a2 += g2 * s2
        b2 += g2 * x2
        a3 += g3 * s3
        b3 += g3 * x3
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)
    store_partials(
        PART + part_strides[0], b0, b1, b2, b3, z, cols, cmask, part_strides, BH, CB
    )


@TritonLauncher
@triton.jit
def _gate_gradient_kernel(
    SUMS, GATE, GRAD_GATE, temperature, eps, D: tl.constexpr, CB: tl.constexpr
):
    # The chain from the sums over T (SUMS[0] for alpha, SUMS[1] for beta) to
    # the gate's gradient, op by op as eager autograd runs it.
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < D
    grad_alpha = tl.load(SUMS + cols, mask=cmask, other=0.0)
    grad_beta = tl.load(SUMS + D + cols, mask=cmask, other=0.0)
    alpha, beta, sigmoid_neg, one_plus_beta, alpha_squared = _coefficients(
        GATE, cols, cmask, temperature, eps
    )
    grad_clamped = tl.math.div_rn(grad_alpha, 2.0 * alpha)  # sqrt
    # clamp: ATen's backward passes no gradient where alpha ** 2 == eps
    grad_squared = tl.where(alpha_squared > eps, grad_clamped, 0.0)
    grad_sigmoid_neg = grad_squared * one_plus_beta  # mul
    grad_beta = grad_beta + grad_squared * sigmoid_neg  # mul, then 1 + beta
    grad_neg = (grad_sigmoid_neg * (1.0 - sigmoid_neg)) * sigmoid_neg  # sigmoid
    grad_s = (grad_beta * (1.0 - beta)) * beta + -grad_neg  # sigmoid, neg
    grad_gate = grad_s * _inv(temperature)  # the division by temperature
    tl.store(GRAD_GATE + cols, grad_gate.to(GRAD_GATE.dtype.element_ty), mask=cmask)


def covers(stream_TD, branch_TD, gate_D) -> bool:
    """Whether these kernels take the inputs: contiguous fp32 ``stream_TD``
    and bf16 ``branch_TD`` [T, D] with T >= 1, and bf16 ``gate_D`` [D], with
    D a multiple of 4."""
    return (
        stream_TD.dtype == torch.float32
        and branch_TD.dtype == torch.bfloat16
        and gate_D.dtype == torch.bfloat16
        and stream_TD.dim() == 2
        and branch_TD.shape == stream_TD.shape
        and gate_D.shape == (stream_TD.shape[1],)
        and stream_TD.shape[0] >= 1
        and stream_TD.shape[1] % 4 == 0
        and stream_TD.is_contiguous()
        and branch_TD.is_contiguous()
        and gate_D.is_contiguous()
    )


def forward(stream_TD, branch_TD, gate_D, *, temperature: float, eps: float):
    """``alpha * stream_TD + beta * branch_TD``, fp32 ``[T, D]``."""
    t, d = stream_TD.shape
    out = torch.empty_like(stream_TD)
    # one grid axis: a second one would cap T at 65535 row blocks
    grid = (cdiv(d, _FORWARD_COLUMNS) * cdiv(t, _FORWARD_ROWS),)
    _forward_kernel[grid](
        stream_TD,
        branch_TD,
        gate_D,
        out,
        t,
        temperature,
        eps,
        D=d,
        BR=_FORWARD_ROWS,
        CB=_FORWARD_COLUMNS,
        num_warps=_FORWARD_WARPS,
        **_OPTIONS,
    )
    return out


def backward(grad_TD, stream_TD, branch_TD, gate_D, *, temperature: float, eps: float):
    """``(grad_stream_TD, grad_branch_TD, grad_gate_D)`` for ``forward``'s
    output gradient ``grad_TD`` (contiguous fp32)."""
    t, d = stream_TD.shape
    dev = stream_TD.device
    grad_stream = torch.empty_like(stream_TD)
    grad_branch = torch.empty_like(branch_TD)
    grad_gate = torch.empty_like(gate_D)
    sums = torch.empty(2, d, device=dev, dtype=torch.float32)
    for k, (row0, n) in enumerate(row_pieces(t, d, element_size=4)):
        height, ctas, stride = column_sum_config(n, d, dev)
        part = partials(2, d, height, ctas, dev)
        rows = slice(row0, row0 + n)
        _backward_partial_kernel[(cdiv(d, _COLUMNS), ctas)](
            grad_TD[rows],
            stream_TD[rows],
            branch_TD[rows],
            gate_D,
            grad_stream[rows],
            grad_branch[rows],
            part,
            n,
            stride,
            part.stride(),
            temperature,
            eps,
            D=d,
            BH=height,
            CB=_COLUMNS,
            num_warps=_BACKWARD_WARPS,
            **_OPTIONS,
        )
        combine(part, sums, ctas, accumulate=k > 0)
    _gate_gradient_kernel[(cdiv(d, _COLUMNS),)](
        sums, gate_D, grad_gate, temperature, eps, D=d, CB=_COLUMNS, **_OPTIONS
    )
    return grad_stream, grad_branch, grad_gate
