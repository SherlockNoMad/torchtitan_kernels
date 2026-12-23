# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``cos_sin_vision_rope``, bitwise with its native
reference.

Dims: T patches, H heads, D head dim, F = D / 2 (the rotate-half split).
A (patch, head) row of the query (or key) is D bf16 values ``x1 = x[:F]``,
``x2 = x[F:]``; the patch's ``rope_cache`` row is fp32 ``cos1 | cos2 | sin1 |
sin2``, F each.

One kernel rotates the query and the key, forward and backward. Its lanes
are the T * H * F (row, i) pairs, ``x1[i]`` with ``x2[i]``, in order: a
program takes a contiguous block of them, so it loads and stores each
element once, with no idle lanes for an F that isn't a power of two (36 at
the 72-wide heads), and loads each patch's cos/sin halves once for the
query and the key. In fp32, as eager computes (each product rounded to
fp32, no FMA)::

    forward:   out1  = x1 * cos1 + (-x2) * sin1
               out2  = x2 * cos2 + x1 * sin2
    backward:  grad1 = g1 * cos1 + g2 * sin2 + 0
               grad2 = g2 * cos2 + -(g1 * sin1) + 0

each cast once to bf16 (round to nearest even). The backward is eager
autograd's: the add's gradient goes to both products; ``x * cos`` passes
``g * cos``, and the rotate-half product passes ``g * sin`` back through the
cat, the negation and the two slices. The three terms accumulate into the
fp32 upcast's gradient; each slice's term is zero on the other half, so its
``+ 0`` turns a ``-0`` sum into ``+0``, as eager's padded slice gradient
does.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

# Launch shape: (row, i) pairs per program and warps, from a sweep over the
# models' dims at 4k to 256k patches. The bits don't depend on it.
_BLOCK_PAIRS = 512
_NUM_WARPS = 4


@triton.jit
def _rotate(
    x_ptr,
    out_ptr,
    rows,
    halves,
    tokens,
    stride_t,
    mask,
    cos1,
    cos2,
    sin1,
    sin2,
    H: tl.constexpr,
    F: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # A row's heads are contiguous (head stride D); the patch stride is free.
    x_offsets = tokens * stride_t + (rows % H) * (2 * F) + halves
    x1 = tl.load(x_ptr + x_offsets, mask=mask).to(tl.float32)
    x2 = tl.load(x_ptr + x_offsets + F, mask=mask).to(tl.float32)
    if BACKWARD:
        out1 = x1 * cos1 + x2 * sin2 + 0.0
        out2 = x2 * cos2 + -(x1 * sin1) + 0.0
    else:
        out1 = x1 * cos1 + (-x2) * sin1
        out2 = x2 * cos2 + x1 * sin2
    out_offsets = rows * (2 * F) + halves
    tl.store(out_ptr + out_offsets, out1.to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + out_offsets + F, out2.to(tl.bfloat16), mask=mask)


@triton.jit
def _rotate_kernel(
    query_ptr,
    key_ptr,
    cache_ptr,
    query_out_ptr,
    key_out_ptr,
    num_pairs,
    query_stride_t,
    key_stride_t,
    H: tl.constexpr,
    F: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pairs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = pairs < num_pairs
    rows = pairs // F
    halves = pairs % F
    tokens = rows // H
    # rope_cache is contiguous [T, 1, 4F]: cos1 | cos2 | sin1 | sin2.
    cache_offsets = tokens * (4 * F) + halves
    cos1 = tl.load(cache_ptr + cache_offsets, mask=mask)
    cos2 = tl.load(cache_ptr + cache_offsets + F, mask=mask)
    sin1 = tl.load(cache_ptr + cache_offsets + 2 * F, mask=mask)
    sin2 = tl.load(cache_ptr + cache_offsets + 3 * F, mask=mask)
    _rotate(
        query_ptr,
        query_out_ptr,
        rows,
        halves,
        tokens,
        query_stride_t,
        mask,
        cos1,
        cos2,
        sin1,
        sin2,
        H,
        F,
        BACKWARD,
    )
    _rotate(
        key_ptr,
        key_out_ptr,
        rows,
        halves,
        tokens,
        key_stride_t,
        mask,
        cos1,
        cos2,
        sin1,
        sin2,
        H,
        F,
        BACKWARD,
    )


def covers(
    query: torch.Tensor, key: torch.Tensor | None, rope_cache: torch.Tensor
) -> bool:
    """CUDA tensors on one device: a bf16 query and key of one shape
    ``[T, H, D]`` with D even, and a contiguous fp32 ``rope_cache``
    ``[T, 1, 2D]`` that takes no gradient. Any strides for the query and
    key (``row_layout`` copies other layouts first)."""
    return (
        key is not None
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and rope_cache.dtype == torch.float32
        and query.dim() == 3
        and query.shape[2] % 2 == 0
        and key.shape == query.shape
        and rope_cache.shape == (query.shape[0], 1, 2 * query.shape[2])
        and query.is_cuda
        and key.device == query.device
        and rope_cache.device == query.device
        and rope_cache.is_contiguous()
        and not rope_cache.requires_grad
    )


def row_layout(x: torch.Tensor) -> torch.Tensor:
    """``x`` ``[T, H, D]`` if its heads are contiguous rows (head stride D,
    unit stride), whatever its patch stride; else a contiguous copy."""
    if x.stride(2) == 1 and (x.stride(1) == x.shape[2] or x.shape[1] == 1):
        return x
    return x.contiguous()


def rotate(
    query: torch.Tensor,
    key: torch.Tensor,
    rope_cache: torch.Tensor,
    *,
    backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The query and key (``row_layout`` layouts), rotated by ``rope_cache``
    (forward), or the output gradients rotated back (``backward``); each
    contiguous ``[T, H, D]``."""
    _, num_heads, head_dim = query.shape
    query_out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    key_out = torch.empty(key.shape, dtype=key.dtype, device=key.device)
    num_pairs = query.numel() // 2
    if num_pairs:
        _rotate_kernel[(triton.cdiv(num_pairs, _BLOCK_PAIRS),)](
            query,
            key,
            rope_cache,
            query_out,
            key_out,
            num_pairs,
            query.stride(0),
            key.stride(0),
            H=num_heads,
            F=head_dim // 2,
            BACKWARD=backward,
            BLOCK=_BLOCK_PAIRS,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    return query_out, key_out
