# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``complex_vision_rope``, bitwise with its native
reference.

Dims: T patches, H heads, D head dim, F = D / 2 pairs, HF = H * F pairs per
patch. A patch's query (or key) is HF contiguous bf16 pairs
``(x[2j], x[2j + 1])``; pair ``h * F + j`` rotates by ``rope_cache[t, 0, j]
= c + i s``.

One kernel rotates the query and the key, forward and backward: each bf16
pair is loaded as one int32 and each complex64 rotation as one int64, and
the rotated pair is stored as one int32. In fp32, as eager CUDA's complex
multiply (``c10::complex``) compiles::

    out[2j]     = fma(x[2j], c, -(x[2j + 1] * s))
    out[2j + 1] = fma(x[2j + 1], c, x[2j] * s)

each cast once to bf16 (round to nearest even). The forward rotates by
``s``; the backward rotates the output gradients by the conjugate, ``-s``,
as eager's ``grad * rope_cache.conj()``.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher

# Launch shape: 2048 pairs per program, 32 patches by 64 pairs (the best of
# a sweep over the models' dims at 4k to 256k patches; 64 divides every
# model's H * F from 64 up), and more patches when a patch has fewer pairs.
# The bits don't depend on it.
_BLOCK_PAIRS = 2048
_BLOCK_C = 64
_NUM_WARPS = 8


@triton.jit
def _rotate(x_ptr, out_ptr, offsets, mask, c, s):
    pairs = tl.load(x_ptr + offsets, mask=mask)
    # A bf16 is the high half of the fp32 of the same value; x[2j] is the
    # pair's low half (little endian).
    x0 = (pairs << 16).to(tl.float32, bitcast=True)
    x1 = (pairs & -65536).to(tl.float32, bitcast=True)
    out0 = tl.fma(x0, c, -(x1 * s)).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    out1 = tl.fma(x1, c, x0 * s).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    tl.store(
        out_ptr + offsets, out0.to(tl.int32) | (out1.to(tl.int32) << 16), mask=mask
    )


@TritonLauncher
@triton.jit
def _rotate_kernel(
    query_ptr,
    key_ptr,
    rope_ptr,
    query_out_ptr,
    key_out_ptr,
    num_tokens,
    F: tl.constexpr,
    HF: tl.constexpr,
    CONJUGATE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Consecutive programs take consecutive pair chunks of one patch block,
    # so the programs in flight read and write one contiguous span.
    num_chunks: tl.constexpr = (HF + BLOCK_C - 1) // BLOCK_C
    tokens = (tl.program_id(0) // num_chunks).to(tl.int64) * BLOCK_T + tl.arange(
        0, BLOCK_T
    )
    columns = (tl.program_id(0) % num_chunks) * BLOCK_C + tl.arange(0, BLOCK_C)
    if HF % BLOCK_C == 0:
        mask = (tokens < num_tokens)[:, None]
    else:
        mask = (tokens < num_tokens)[:, None] & (columns < HF)[None, :]
    rotations = tl.load(
        rope_ptr.to(tl.pointer_type(tl.int64))
        + tokens[:, None] * F
        + (columns % F)[None, :],
        mask=mask,
    )
    c = rotations.to(tl.int32).to(tl.float32, bitcast=True)
    s = (rotations >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    if CONJUGATE:
        s = -s
    offsets = tokens[:, None] * HF + columns[None, :]
    int32 = tl.pointer_type(tl.int32)
    _rotate(query_ptr.to(int32), query_out_ptr.to(int32), offsets, mask, c, s)
    _rotate(key_ptr.to(int32), key_out_ptr.to(int32), offsets, mask, c, s)


def covers(
    query: torch.Tensor, key: torch.Tensor | None, rope_cache: torch.Tensor
) -> bool:
    """Contiguous CUDA tensors on one device: a bf16 query and key of one
    shape ``[T, H, D]`` with D even, and a complex64 ``rope_cache``
    ``[T, 1, D / 2]`` that takes no gradient."""
    return (
        key is not None
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and rope_cache.dtype == torch.complex64
        and query.dim() == 3
        and query.shape[2] % 2 == 0
        and key.shape == query.shape
        and rope_cache.shape == (query.shape[0], 1, query.shape[2] // 2)
        and query.is_cuda
        and key.device == query.device
        and rope_cache.device == query.device
        and query.is_contiguous()
        and key.is_contiguous()
        and rope_cache.is_contiguous()
        and not rope_cache.requires_grad
    )


def rotate(
    query: torch.Tensor,
    key: torch.Tensor,
    rope_cache: torch.Tensor,
    *,
    conjugate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The query and key, contiguous bf16 ``[T, H, D]`` aligned to whole
    pairs, each rotated by ``rope_cache`` (by its conjugate if
    ``conjugate``)."""
    query_out = torch.empty_like(query)
    key_out = torch.empty_like(key)
    num_tokens, num_heads, head_dim = query.shape
    num_pairs = num_heads * head_dim // 2
    if query.numel():
        block_c = min(_BLOCK_C, next_power_of_2(num_pairs))
        block_t = _BLOCK_PAIRS // block_c
        num_blocks = cdiv(num_tokens, block_t) * cdiv(num_pairs, block_c)
        _rotate_kernel[(num_blocks,)](
            query,
            key,
            torch.view_as_real(rope_cache),
            query_out,
            key_out,
            num_tokens,
            F=head_dim // 2,
            HF=num_pairs,
            CONJUGATE=conjugate,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    return query_out, key_out
