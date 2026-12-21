# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``gpt_oss_expand_grouped_bias``, bitwise with its native
reference under deterministic algorithms.

Dims: R routed rows, E experts, O bias features. Expert ``e`` owns rows
``[offsets_E[e - 1], offsets_E[e])`` (from 0 for ``e = 0``); rows from
``offsets_E[E - 1]`` on are the tail.

- Forward: row ``r`` is a copy of ``bias_EO[e]`` for the expert that owns
  it, ``e`` = the number of experts whose row end is ``<= r``; tail rows are
  +0, as native's appended zero row.
- Backward: native's ``index_add`` into a zero ``[E + 1, O]`` gradient,
  which under deterministic algorithms is a sorted ``index_put_`` with
  ``accumulate``: it adds each expert's rows one at a time in row order, in
  fp32, rounding to ``bias_EO``'s dtype after each add. Each program here
  walks one expert's rows for a strip of columns in that order with the same
  roundings, from +0. (For bf16 the compiler may emit bf16 adds, which round
  once; that equals rounding the fp32 sum, as fp32 has more than twice
  bf16's precision plus two bits.) The tail rows' gradient is dropped.

Each row of the walk is a dependent add, so the walk loads ``UNROLL`` rows
at a time before adding them. The longest expert bounds the backward's
time: a walk runs at about 27 GPU cycles per row on its own.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher

# The forward's expert search compares each row with every expert's row end.
MAX_EXPERTS = 1024

# Launch shapes (the best of sweeps on the models' dims); the arithmetic
# order doesn't depend on them.
# Forward: 16 KB of bf16 per program. Programs of 4 KB or less run slower at
# 4k and 16k tokens: the GPU starts programs at a limited rate.
_FORWARD = dict(BLOCK_R=8, BLOCK_O=1024, num_warps=8)
# One warp per (64-column strip, expert); each thread loads UNROLL rows of
# its 2 columns, 512 bytes, before adding them.
_BACKWARD = {
    torch.bfloat16: dict(BLOCK_O=64, UNROLL=128, num_warps=1, maxnreg=255),
    torch.float32: dict(BLOCK_O=64, UNROLL=64, num_warps=1, maxnreg=255),
}


@TritonLauncher
@triton.jit
def _forward_kernel(
    bias_ptr,
    offsets_ptr,
    out_ptr,
    num_rows,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    O: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    # Consecutive programs take consecutive column strips of a row block, so
    # the programs in flight write one contiguous span of the output.
    num_strips: tl.constexpr = (O + BLOCK_O - 1) // BLOCK_O
    row0 = (tl.program_id(0) // num_strips).to(tl.int64) * BLOCK_R
    rows_R = row0 + tl.arange(0, BLOCK_R)
    cols = (tl.program_id(0) % num_strips) * BLOCK_O + tl.arange(0, BLOCK_O)
    experts = tl.arange(0, E_POW2)
    ends_E = tl.load(offsets_ptr + experts, mask=experts < E, other=2**31 - 1)
    # The expert that owns a row is the number of experts whose row end is
    # <= the row; E for a tail row. One reduction counts for the block's
    # first row (low 16 bits; E <= MAX_EXPERTS < 2**16) and last row (high
    # 16 bits).
    last = tl.minimum(row0 + BLOCK_R, num_rows) - 1
    counts = tl.sum(
        (ends_E <= row0).to(tl.int32) + ((ends_E <= last).to(tl.int32) << 16), axis=0
    )
    first_expert = counts & 0xFFFF
    dst = out_ptr + rows_R[:, None] * O + cols[None, :]
    mask = (rows_R < num_rows)[:, None] & (cols < O)[None, :]
    if first_expert == counts >> 16:
        # One expert owns every row of the block: load its bias strip once.
        bias = tl.load(
            bias_ptr + first_expert.to(tl.int64) * O + cols,
            mask=(cols < O) & (first_expert < E),
            other=0.0,
        )
        tl.store(dst, tl.broadcast_to(bias[None, :], [BLOCK_R, BLOCK_O]), mask=mask)
    else:
        expert_R = tl.sum((ends_E[None, :] <= rows_R[:, None]).to(tl.int32), axis=1)
        bias_RO = tl.load(
            bias_ptr + expert_R.to(tl.int64)[:, None] * O + cols[None, :],
            mask=(expert_R < E)[:, None] & (cols < O)[None, :],
            other=0.0,
        )
        tl.store(dst, bias_RO, mask=mask)


@TritonLauncher
@triton.jit
def _backward_kernel(
    grad_ptr,
    offsets_ptr,
    out_ptr,
    O: tl.constexpr,
    BLOCK_O: tl.constexpr,
    UNROLL: tl.constexpr,
):
    expert = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0).to(tl.int64) * BLOCK_O + tl.arange(0, BLOCK_O)
    # Unmasked loads when the strips tile O.
    if O % BLOCK_O == 0:
        col_mask = None
    else:
        col_mask = cols < O
    start = tl.load(offsets_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(offsets_ptr + expert).to(tl.int64)
    dtype = out_ptr.dtype.element_ty
    acc = tl.zeros([BLOCK_O], dtype)
    # O is a constant, so row i of a block is an immediate offset.
    ptrs = grad_ptr + start * O + cols
    num_blocks = (end - start) // UNROLL
    for _ in range(num_blocks):
        for i in tl.static_range(UNROLL):
            grad = tl.load(ptrs + i * O, mask=col_mask)
            acc = (acc.to(tl.float32) + grad.to(tl.float32)).to(dtype)
        ptrs += UNROLL * O
    # The last partial block: rows past the end load -0, which adds exactly.
    row0 = start + num_blocks * UNROLL
    for i in tl.static_range(UNROLL):
        mask = row0 + i < end
        if O % BLOCK_O != 0:
            mask = mask & col_mask
        grad = tl.load(ptrs + i * O, mask=mask, other=-0.0)
        acc = (acc.to(tl.float32) + grad.to(tl.float32)).to(dtype)
    tl.store(out_ptr + expert * O + cols, acc, mask=col_mask)


def covers(bias_EO: torch.Tensor, offsets_E: torch.Tensor, output_rows: int) -> bool:
    """A contiguous bf16 or fp32 CUDA ``bias_EO`` [E, O] with 1 <= E <= 1024
    and O >= 1, a contiguous int32 ``offsets_E`` [E] on its device, and
    ``output_rows`` >= 0."""
    return (
        bias_EO.dim() == 2
        and bias_EO.dtype in _BACKWARD
        and bias_EO.is_cuda
        and bias_EO.is_contiguous()
        and 1 <= bias_EO.shape[0] <= MAX_EXPERTS
        and bias_EO.shape[1] >= 1
        and offsets_E.dtype == torch.int32
        and offsets_E.shape == bias_EO.shape[:1]
        and offsets_E.device == bias_EO.device
        and offsets_E.is_contiguous()
        and output_rows >= 0
    )


def forward(
    bias_EO: torch.Tensor, offsets_E: torch.Tensor, output_rows: int
) -> torch.Tensor:
    """``bias_RO``: each row its expert's bias, tail rows +0."""
    num_experts, num_features = bias_EO.shape
    out = torch.empty(
        output_rows, num_features, dtype=bias_EO.dtype, device=bias_EO.device
    )
    if output_rows:
        num_strips = cdiv(num_features, _FORWARD["BLOCK_O"])
        num_blocks = cdiv(output_rows, _FORWARD["BLOCK_R"])
        _forward_kernel[(num_blocks * num_strips,)](
            bias_EO,
            offsets_E,
            out,
            output_rows,
            E=num_experts,
            E_POW2=next_power_of_2(num_experts),
            O=num_features,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
            **_FORWARD,
        )
    return out


def backward(
    grad_RO: torch.Tensor, offsets_E: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """``grad_EO``: each expert's rows of a contiguous ``grad_RO`` added in
    row order, rounding to its dtype after each add."""
    num_features = grad_RO.shape[1]
    out = torch.empty(
        num_experts, num_features, dtype=grad_RO.dtype, device=grad_RO.device
    )
    config = _BACKWARD[grad_RO.dtype]
    _backward_kernel[(cdiv(num_features, config["BLOCK_O"]), num_experts)](
        grad_RO,
        offsets_E,
        out,
        O=num_features,
        enable_fp_fusion=False,
        enable_reflect_ftz=False,
        **config,
    )
    return out
