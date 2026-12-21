# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``clamped_swiglu`` that match its native reference bit
for bit on the validated environment below.

Native (eager) runs bf16 ops, each computing in fp32 and rounding its result
to bf16:

- ``g = gate.clamp(max=limit)``, ``u = up.clamp(-limit, limit)``;
- ``t = alpha * g``: the product with ``float(alpha)``;
- ``sig = sigmoid(t) = 1 / (1 + exp(-t))``, with the accurate ``expf`` and a
  correctly rounded reciprocal;
- ``s = g * sig``;
- ``out = addcmul(s, s, u)``: ``fma(s, u, s)``.

Its backward (eager autograd) rounds after each op too, given the output
gradient ``d``: ``s``'s gradient is ``d + bf16(d * u)`` (addcmul's ``self``
and ``tensor1`` are both ``s``), ``u``'s ``bf16(d * s)``; the sigmoid's
backward is ``ds * (sig * (1 - sig))`` in fp32 for ``ds = bf16(grad_s * g)``;
``g``'s gradient is ``bf16(grad_s * sig) + bf16(grad_t * alpha)``. The clamps
pass a gradient where their input is strictly inside the bf16-rounded bounds
and write +0 elsewhere (NaN included).

These kernels recompute every intermediate from ``gate_up_T2F`` with the same
roundings, in the same order, with no fma contraction: one launch forward
(``out``) and one backward (both halves of ``gate_up_T2F``'s gradient). Each
program takes a block of consecutive elements of the flattened ``[T, F]``.
F, ``alpha`` and ``limit`` are compile-time constants (one compile per model
config): the forward finds a block's first row with one int64 division and
the rest of its index math is int32, dividing by the constant F.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103), Triton 3.9.0. ``expf`` and the reciprocal are libdevice's, as in
native's CUDA kernels.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher

# Launch shapes, tuned on GB300 at gpt-oss's F = 2880; they don't change the
# bits.
_FORWARD_BLOCK = 1024
_FORWARD_WARPS = 2
_BACKWARD_BLOCK = 512
_BACKWARD_WARPS = 1
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _bf16(x):
    # Round to bf16 and back: an eager bf16 op's result.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _activation(gate, up, ALPHA: tl.constexpr, LIMIT: tl.constexpr):
    # native's intermediates, each rounded as its eager op rounds it.
    g = _bf16(tl.minimum(gate, LIMIT, tl.PropagateNan.ALL))
    t = _bf16(g * ALPHA)
    sig = _bf16(libdevice.rcp_rn(1.0 + libdevice.exp(-t)))
    s = _bf16(g * sig)
    u = _bf16(
        tl.minimum(
            tl.maximum(up, -LIMIT, tl.PropagateNan.ALL), LIMIT, tl.PropagateNan.ALL
        )
    )
    return g, sig, s, u


@triton.jit
def _block(N, F: tl.constexpr, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    # Program p's BLOCK elements of the flattened [T, F]: their offsets in
    # [T, F] and in [T, 2, F] (gate), and the mask. The row and column of the
    # first element take one int64 division per program; the rest of the
    # index math is int32 (a block spans fewer than 2^31 / (2 F) rows).
    start = tl.program_id(0).to(tl.int64) * BLOCK
    row = start // F
    k = (start - row * F).to(tl.int32) + tl.arange(0, BLOCK)
    rows = k // F
    offs = start + tl.arange(0, BLOCK)
    gate_offs = row * (2 * F) + (rows * (2 * F) + (k - rows * F))
    if EVEN:
        mask = tl.full([BLOCK], True, tl.int1)
    else:
        mask = tl.arange(0, BLOCK) < N - start
    return offs, gate_offs, mask


@triton.jit
def _block_int64(N, F: tl.constexpr, BLOCK: tl.constexpr):
    # As _block, with each element's row and column from an int64 division by
    # F. Slower in the forward (8% at 256k tokens) but 1% faster in the
    # backward, whose larger body schedules better this way (measured on
    # GB300).
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    return offs, offs % F + (2 * F) * (offs // F), offs < N


@TritonLauncher
@triton.jit
def _forward_kernel(
    GU,
    OUT,
    N,
    F: tl.constexpr,
    ALPHA: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    offs, gate_offs, mask = _block(N, F, BLOCK, EVEN)
    gate = tl.load(GU + gate_offs, mask=mask).to(tl.float32)
    up = tl.load(GU + gate_offs + F, mask=mask).to(tl.float32)
    _, _, s, u = _activation(gate, up, ALPHA, LIMIT)
    tl.store(OUT + offs, tl.fma(s, u, s).to(tl.bfloat16), mask=mask)


@TritonLauncher
@triton.jit
def _backward_kernel(
    GRAD,
    GU,
    GRAD_GU,
    N,
    F: tl.constexpr,
    ALPHA: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs, gate_offs, mask = _block_int64(N, F, BLOCK)
    d = tl.load(GRAD + offs, mask=mask).to(tl.float32)
    gate = tl.load(GU + gate_offs, mask=mask).to(tl.float32)
    up = tl.load(GU + gate_offs + F, mask=mask).to(tl.float32)
    g, sig, s, u = _activation(gate, up, ALPHA, LIMIT)
    # addcmul(s, s, u): u's gradient d * s; s's, d from self plus d * u from
    # tensor1.
    grad_u = _bf16(d * s)
    grad_s = _bf16(d + _bf16(d * u))
    # s = g * sig, sig = sigmoid(t), t = alpha * g.
    grad_t = _bf16(_bf16(grad_s * g) * (sig * (1.0 - sig)))
    grad_g = _bf16(_bf16(grad_s * sig) + _bf16(grad_t * ALPHA))
    # The clamps' gradients: through where the input is strictly inside the
    # bf16-rounded bounds, else +0.
    bound = _bf16(tl.full([1], LIMIT, tl.float32))
    grad_gate = tl.where(gate < bound, grad_g, 0.0)
    grad_up = tl.where((up > -bound) & (up < bound), grad_u, 0.0)
    tl.store(GRAD_GU + gate_offs, grad_gate.to(tl.bfloat16), mask=mask)
    tl.store(GRAD_GU + gate_offs + F, grad_up.to(tl.bfloat16), mask=mask)


def covers(gate_up_T2F: torch.Tensor) -> bool:
    """Whether these kernels take ``gate_up_T2F``: a contiguous bf16 CUDA
    ``[T, 2, F]`` with T >= 1 and F >= 1 (any alpha and limit)."""
    return (
        gate_up_T2F.dim() == 3
        and gate_up_T2F.shape[1] == 2
        and gate_up_T2F.dtype == torch.bfloat16
        and gate_up_T2F.is_cuda
        and gate_up_T2F.numel() > 0
        and gate_up_T2F.is_contiguous()
    )


def _grid(num_elements: int, block: int) -> tuple[int]:
    return (cdiv(num_elements, block),)


def forward(gate_up_T2F: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    """native's output, a contiguous bf16 ``[T, F]``."""
    num_tokens, _, hidden_dim = gate_up_T2F.shape
    out_TF = torch.empty(
        num_tokens, hidden_dim, dtype=gate_up_T2F.dtype, device=gate_up_T2F.device
    )
    num_elements = out_TF.numel()
    _forward_kernel[_grid(num_elements, _FORWARD_BLOCK)](
        gate_up_T2F,
        out_TF,
        num_elements,
        F=hidden_dim,
        ALPHA=float(alpha),
        LIMIT=float(limit),
        BLOCK=_FORWARD_BLOCK,
        EVEN=num_elements % _FORWARD_BLOCK == 0,
        num_warps=_FORWARD_WARPS,
        **_OPTIONS,
    )
    return out_TF


def backward(
    grad_TF: torch.Tensor, gate_up_T2F: torch.Tensor, alpha: float, limit: float
) -> torch.Tensor:
    """``gate_up_T2F``'s gradient for the output gradient ``grad_TF``
    (contiguous), a contiguous bf16 ``[T, 2, F]``."""
    num_tokens, _, hidden_dim = gate_up_T2F.shape
    grad_T2F = torch.empty_like(gate_up_T2F)
    num_elements = grad_TF.numel()
    _backward_kernel[_grid(num_elements, _BACKWARD_BLOCK)](
        grad_TF,
        gate_up_T2F,
        grad_T2F,
        num_elements,
        F=hidden_dim,
        ALPHA=float(alpha),
        LIMIT=float(limit),
        BLOCK=_BACKWARD_BLOCK,
        num_warps=_BACKWARD_WARPS,
        **_OPTIONS,
    )
    return grad_T2F
