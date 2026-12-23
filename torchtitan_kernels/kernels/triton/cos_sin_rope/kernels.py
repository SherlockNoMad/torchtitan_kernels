# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``cos_sin_rope``, bitwise with its native reference.

Dims: T tokens, H heads (N for the query, K for the key), R rotary width,
F = R / 2 (each head's halves), HF = H * F column pairs per token. Token t's
query (or key) is H rows of R bf16, each row contiguous, at any token and head
strides (the first R columns of wider rows included). Column j of a head and
its partner j + F rotate together by token t's cache row ``cache_PC[p]``,
``p = positions_T[t]``: ``c = cos[p, j]``, ``c' = cos[p, j + F]``,
``s = sin[p, j]``, ``s' = sin[p, j + F]`` (the row is cos then sin, R each).

Native computes ``x * cos + cat(-x2, x1) * sin`` in fp32 with each op rounded
(no fma), then casts to bf16; its backward, from autograd, adds the two zero
padded slice gradients of ``cat`` (one is +0 at each column) and then the
``cos`` term. Per pair, with x (or the output gradient g) widened to fp32:

    forward:   out[j]     = x[j] * c + (-x[j + F]) * s
               out[j + F] = x[j + F] * c' + x[j] * s'
    backward:  dx[j]      = (g[j + F] * s' + 0.0) + g[j] * c
               dx[j + F]  = (-(g[j] * s) + 0.0) + g[j + F] * c'

each cast once to bf16 (round to nearest even); ``+ 0.0`` turns a -0 into +0,
as native's padding does.

One launch rotates the query and the key (the query's programs, then the
key's), forward and backward. A program takes BLOCK_T tokens and all their
heads (with few tokens, one step's), BLOCK_H heads per step: it loads each
token's 4 cache values per column pair once, then for each step a head's first
half and its partners (8 or 16 consecutive columns of each per thread, 16-byte
loads), and stores both halves of the result. Offsets are int32 within a
program, from its first token's int64 offset, so any size runs.

Positions are checked on the device as eager indexing checks them: a negative
position counts from the cache's end, and one outside ``[-P, P)`` stops the
program with a device-side assert.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

# Launch shape, from the query's column pairs per token (H * R / 2): up to
# 512, 2 warps of 8 pairs per thread and up to 4 heads per step; above, 1 warp
# of 16 pairs per thread and up to 16 heads per step (the best of a sweep of
# both and three others over every model's layout at 4k to 64k tokens). With
# fewer token blocks than _MIN_TOKEN_BLOCKS (RL's short calls), a program
# takes one step's heads, for more programs. The bits don't depend on it.
_SMALL_PAIRS = 512
_MIN_TOKEN_BLOCKS = 1024


def _launch(query_pairs: int) -> tuple[int, int, int]:
    """``(pairs per thread, warps, most heads per step)``."""
    return (8, 2, 4) if query_pairs <= _SMALL_PAIRS else (16, 1, 16)


@triton.jit
def _rotate_rows(
    x_ptr,
    out_ptr,
    positions_ptr,
    cache_ptr,
    block,
    num_tokens,
    num_positions,
    stride_t,
    stride_h,
    H: tl.constexpr,
    R: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    CHUNK_H: tl.constexpr,
):
    # Block ``block`` of one tensor: BLOCK_T tokens by CHUNK_H heads (a
    # multiple of BLOCK_H, or all H), BLOCK_H heads at a time; each token's
    # cache values are loaded once. Consecutive blocks take consecutive head
    # chunks of one token block. Offsets are int32 relative to the block's
    # first token (int64).
    F: tl.constexpr = R // 2
    FP: tl.constexpr = triton.next_power_of_2(F)
    num_chunks: tl.constexpr = (H + CHUNK_H - 1) // CHUNK_H
    first = (block // num_chunks).to(tl.int64) * BLOCK_T
    h_first = (block % num_chunks) * CHUNK_H
    tokens = tl.arange(0, BLOCK_T)[:, None, None]
    heads = tl.arange(0, BLOCK_H)[None, :, None]
    j = tl.arange(0, FP)[None, None, :]
    token_mask = tokens < num_tokens - first
    if FP != F:
        token_mask = token_mask & (j < F)
    x_block = x_ptr + first * stride_t
    out_block = out_ptr + first * (H * R)
    positions = tl.load(positions_ptr + first + tokens, mask=token_mask, other=0)
    positions = tl.where(positions < 0, positions + num_positions, positions)
    tl.device_assert(
        ((positions >= 0) & (positions < num_positions)) | ~token_mask,
        "cos_sin_rope: position out of range",
    )
    row = cache_ptr + positions * (2 * R) + j
    c1 = tl.load(row, mask=token_mask)
    c2 = tl.load(row + F, mask=token_mask)
    s1 = tl.load(row + R, mask=token_mask)
    s2 = tl.load(row + (R + F), mask=token_mask)
    for h0 in tl.static_range(0, CHUNK_H, BLOCK_H):
        if H % CHUNK_H == 0 and CHUNK_H % BLOCK_H == 0:
            mask = token_mask
        else:
            mask = token_mask & (heads < H - h_first - h0)
        offsets = tokens * stride_t + (h_first + h0 + heads) * stride_h + j
        x1 = tl.load(x_block + offsets, mask=mask).to(tl.float32)
        x2 = tl.load(x_block + offsets + F, mask=mask).to(tl.float32)
        if BACKWARD:
            out1 = (x2 * s2 + 0.0) + x1 * c1
            out2 = (-(x1 * s1) + 0.0) + x2 * c2
        else:
            out1 = x1 * c1 + (-x2) * s1
            out2 = x2 * c2 + x1 * s2
        out_offsets = tokens * (H * R) + (h_first + h0 + heads) * R + j
        tl.store(out_block + out_offsets, out1.to(tl.bfloat16), mask=mask)
        tl.store(out_block + out_offsets + F, out2.to(tl.bfloat16), mask=mask)


@triton.jit
def _rotate_kernel(
    query_ptr,
    key_ptr,
    positions_ptr,
    cache_ptr,
    query_out_ptr,
    key_out_ptr,
    num_tokens,
    num_positions,
    query_stride_t,
    query_stride_h,
    key_stride_t,
    key_stride_h,
    num_query_blocks,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    HAS_KEY: tl.constexpr,
    BACKWARD: tl.constexpr,
    QUERY_BLOCK_T: tl.constexpr,
    QUERY_BLOCK_H: tl.constexpr,
    QUERY_CHUNK_H: tl.constexpr,
    KEY_BLOCK_T: tl.constexpr,
    KEY_BLOCK_H: tl.constexpr,
    KEY_CHUNK_H: tl.constexpr,
):
    # The query's blocks, then the key's.
    block = tl.program_id(0)
    if HAS_KEY and block >= num_query_blocks:
        _rotate_rows(
            key_ptr,
            key_out_ptr,
            positions_ptr,
            cache_ptr,
            block - num_query_blocks,
            num_tokens,
            num_positions,
            key_stride_t,
            key_stride_h,
            K,
            R,
            BACKWARD,
            KEY_BLOCK_T,
            KEY_BLOCK_H,
            KEY_CHUNK_H,
        )
    else:
        _rotate_rows(
            query_ptr,
            query_out_ptr,
            positions_ptr,
            cache_ptr,
            block,
            num_tokens,
            num_positions,
            query_stride_t,
            query_stride_h,
            N,
            R,
            BACKWARD,
            QUERY_BLOCK_T,
            QUERY_BLOCK_H,
            QUERY_CHUNK_H,
        )


def _blocks(
    num_heads: int, rotary_dim: int, step_pairs: int, max_heads: int
) -> tuple[int, int]:
    """``(BLOCK_T, BLOCK_H)``: BLOCK_H heads (the largest power of 2 dividing
    the head count, at most ``max_heads``) of BLOCK_T tokens per step, about
    ``step_pairs`` column pairs."""
    half = triton.next_power_of_2(rotary_dim // 2)
    block_h = min(num_heads & -num_heads, max_heads, max(1, step_pairs // half))
    block_t = max(1, step_pairs // (block_h * half))
    return block_t, block_h


def _strides(x: torch.Tensor) -> tuple[int, int]:
    # Token and head strides in elements; a size-1 dim's stride is never used.
    return (
        x.stride(0) if x.shape[0] > 1 else 0,
        x.stride(1) if x.shape[1] > 1 else 0,
    )


def in_place(x: torch.Tensor, block_t: int) -> torch.Tensor:
    """``x`` if the kernel can read it in place (contiguous rows, block
    offsets within int32), else a contiguous copy."""
    stride_t, stride_h = _strides(x)
    span = (block_t - 1) * stride_t + (x.shape[1] - 1) * stride_h + x.shape[2]
    if x.stride(2) == 1 and span < 2**31:
        return x
    return x.clone(memory_format=torch.contiguous_format)


def covers(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PC: torch.Tensor,
) -> bool:
    """CUDA tensors on one device: a bf16 query ``[T, N, R]`` and key
    ``[T, K, R]`` (or None) with R even, any strides; contiguous int64
    ``positions_T`` ``[T]``; a contiguous fp32 ``cache_PC`` ``[P, 2 R]``
    that takes no gradient."""
    if query_TNR.dim() != 3 or positions_T is None:
        return False
    num_tokens, _, rotary_dim = query_TNR.shape
    tensors = [query_TNR, positions_T, cache_PC]
    if key_TKR is not None:
        if (
            key_TKR.dim() != 3
            or key_TKR.dtype != torch.bfloat16
            or key_TKR.shape[0] != num_tokens
            or key_TKR.shape[2] != rotary_dim
        ):
            return False
        tensors.append(key_TKR)
    return (
        query_TNR.dtype == torch.bfloat16
        and rotary_dim % 2 == 0
        and positions_T.dtype == torch.int64
        and positions_T.shape == (num_tokens,)
        and positions_T.is_contiguous()
        and cache_PC.dtype == torch.float32
        and cache_PC.dim() == 2
        and cache_PC.shape[1] == 2 * rotary_dim
        and cache_PC.is_contiguous()
        and not cache_PC.requires_grad
        and query_TNR.is_cuda
        and all(t.device == query_TNR.device for t in tensors)
    )


def rotate(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor,
    cache_PC: torch.Tensor,
    *,
    backward: bool,
) -> list[torch.Tensor]:
    """The query (and key) rotated by each token's cache row (forward), or
    the gradients of the query (and key) from those of the outputs
    (``backward``), contiguous bf16 of the input's shape."""
    num_tokens, num_heads, rotary_dim = query_TNR.shape
    num_kv_heads = 1 if key_TKR is None else key_TKR.shape[1]
    pairs_per_thread, num_warps, max_heads = _launch(num_heads * rotary_dim // 2)
    step_pairs = pairs_per_thread * 32 * num_warps
    query_block_t, query_block_h = _blocks(num_heads, rotary_dim, step_pairs, max_heads)
    key_block_t, key_block_h = _blocks(num_kv_heads, rotary_dim, step_pairs, max_heads)
    # A program takes all of its tokens' heads, or with few token blocks one
    # step's (more programs).
    few = triton.cdiv(num_tokens, query_block_t) < _MIN_TOKEN_BLOCKS
    query_chunk_h = query_block_h if few else num_heads
    key_chunk_h = key_block_h if few else num_kv_heads
    query_TNR = in_place(query_TNR, query_block_t)
    outputs = [torch.empty_like(query_TNR, memory_format=torch.contiguous_format)]
    num_query_blocks = num_key_blocks = 0
    if query_TNR.numel():
        num_query_blocks = triton.cdiv(num_tokens, query_block_t) * triton.cdiv(
            num_heads, query_chunk_h
        )
    if key_TKR is not None:
        key_TKR = in_place(key_TKR, key_block_t)
        outputs.append(torch.empty_like(key_TKR, memory_format=torch.contiguous_format))
        if key_TKR.numel():
            num_key_blocks = triton.cdiv(num_tokens, key_block_t) * triton.cdiv(
                num_kv_heads, key_chunk_h
            )
    if num_query_blocks + num_key_blocks:
        key_or_query = query_TNR if key_TKR is None else key_TKR
        _rotate_kernel[(num_query_blocks + num_key_blocks,)](
            query_TNR,
            key_or_query,
            positions_T,
            cache_PC,
            outputs[0],
            outputs[1 if key_TKR is not None else 0],
            num_tokens,
            cache_PC.shape[0],
            *_strides(query_TNR),
            *_strides(key_or_query),
            num_query_blocks,
            N=num_heads,
            K=num_kv_heads,
            R=rotary_dim,
            HAS_KEY=num_key_blocks > 0,
            BACKWARD=backward,
            QUERY_BLOCK_T=query_block_t,
            QUERY_BLOCK_H=query_block_h,
            QUERY_CHUNK_H=query_chunk_h,
            KEY_BLOCK_T=key_block_t,
            KEY_BLOCK_H=key_block_h,
            KEY_CHUNK_H=key_chunk_h,
            num_warps=num_warps,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
            # The positions' device_assert; no other checks.
            debug=True,
            sanitize_overflow=False,
        )
    return outputs
