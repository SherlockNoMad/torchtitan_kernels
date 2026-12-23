# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``complex_rope``, bitwise with its native reference.

Dims: T tokens, H heads (N for the query, K for the key), R rotary width,
F = R / 2 pairs, HF = H * F pairs per token. Token t's query (or key) is H
rows of F bf16 pairs ``(x[2j], x[2j + 1])``, each row contiguous, at any
token and head strides (the last R columns of wider rows included); pair
``h * F + j`` rotates by ``cache_PF[positions_T[t], j] = c + i s``.

One launch rotates the query and the key, forward and backward: each bf16
pair is loaded as one int32 and each complex64 cache entry as one int64,
and the rotated pair is stored as one int32. In fp32, as eager CUDA's
complex multiply (``c10::complex``) compiles::

    out[2j]     = fma(x[2j], c, -(x[2j + 1] * s))
    out[2j + 1] = fma(x[2j + 1], c, x[2j] * s)

each cast once to bf16 (round to nearest even). The forward rotates by
``s`` (``-s`` with ``inverse``, the conjugate cache); the backward rotates
the output gradients by the conjugate of that, as eager's
``grad * cache.conj()``.

Positions are checked on the device as eager indexing checks them: a
negative position counts from the cache's end, and one outside
``[-P, P)`` stops the program with a device-side assert.

With ``save_rows`` the forward also writes each token's cache row
(``[T, F]`` complex64); a backward without positions reads row t for token
t, with no dependent load (see ``__init__.py``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

# Launch shape: 8 pairs per thread (two 16-byte loads), 2 warps for a query
# of up to 512 pairs per token, else 4 (the best of a sweep over the models'
# dims at 16 to 256k tokens). A program takes BLOCK_T tokens by BLOCK_C of a
# token's HF pairs, a whole token's when they fit. The bits don't depend on
# it.
_PAIRS_PER_THREAD = 8


@triton.jit
def _rotate_rows(
    x_ptr,
    out_ptr,
    positions_ptr,
    cache_ptr,
    rows_ptr,
    block,
    num_tokens,
    num_positions,
    stride_t,
    stride_h,
    H: tl.constexpr,
    F: tl.constexpr,
    CONJUGATE: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    SAVE_ROWS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Block ``block`` of one tensor: BLOCK_T tokens by BLOCK_C pair columns.
    # Consecutive blocks take consecutive column chunks of one token block.
    # Offsets are int32 relative to the block's first token (int64).
    HF: tl.constexpr = H * F
    num_chunks: tl.constexpr = (HF + BLOCK_C - 1) // BLOCK_C
    first = (block // num_chunks).to(tl.int64) * BLOCK_T
    tokens = tl.arange(0, BLOCK_T)
    columns = (block % num_chunks) * BLOCK_C + tl.arange(0, BLOCK_C)
    token_mask = tokens < num_tokens - first
    if HF % BLOCK_C == 0:
        mask = token_mask[:, None]
    else:
        mask = token_mask[:, None] & (columns < HF)[None, :]
    int32 = tl.pointer_type(tl.int32)
    offsets = (tokens[:, None] * stride_t + (columns // F)[None, :] * stride_h) + (
        columns % F
    )[None, :]
    pairs = tl.load(x_ptr.to(int32) + first * stride_t + offsets, mask=mask)
    if HAS_POSITIONS:
        positions = tl.load(positions_ptr + first + tokens, mask=token_mask, other=0)
        positions = tl.where(positions < 0, positions + num_positions, positions)
        tl.device_assert(
            ((positions >= 0) & (positions < num_positions)) | ~token_mask,
            "complex_rope: position out of range",
        )
    else:
        # cache_ptr is the tokens' rows, as SAVE_ROWS writes them.
        positions = first + tokens
    int64 = tl.pointer_type(tl.int64)
    rotations = tl.load(
        cache_ptr.to(int64) + positions[:, None] * F + (columns % F)[None, :],
        mask=mask,
    )
    if SAVE_ROWS:
        # Each token's cache row, from its first head's columns.
        tl.store(
            rows_ptr.to(int64) + (first + tokens)[:, None] * F + columns[None, :],
            rotations,
            mask=mask & (columns < F)[None, :],
        )
    c = rotations.to(tl.int32).to(tl.float32, bitcast=True)
    s = (rotations >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    if CONJUGATE:
        s = -s
    # A bf16 is the high half of the fp32 of the same value; x[2j] is the
    # pair's low half (little endian).
    x0 = (pairs << 16).to(tl.float32, bitcast=True)
    x1 = (pairs & -65536).to(tl.float32, bitcast=True)
    out0 = tl.fma(x0, c, -(x1 * s)).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    out1 = tl.fma(x1, c, x0 * s).to(tl.bfloat16).to(tl.uint16, bitcast=True)
    tl.store(
        out_ptr.to(int32) + first * HF + tokens[:, None] * HF + columns[None, :],
        out0.to(tl.int32) | (out1.to(tl.int32) << 16),
        mask=mask,
    )


@triton.jit
def _rotate_kernel(
    query_ptr,
    key_ptr,
    positions_ptr,
    cache_ptr,
    query_out_ptr,
    key_out_ptr,
    rows_ptr,
    num_tokens,
    num_positions,
    query_stride_t,
    query_stride_h,
    key_stride_t,
    key_stride_h,
    num_query_blocks,
    N: tl.constexpr,
    K: tl.constexpr,
    F: tl.constexpr,
    HAS_KEY: tl.constexpr,
    CONJUGATE: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    SAVE_ROWS: tl.constexpr,
    QUERY_BLOCK_T: tl.constexpr,
    QUERY_BLOCK_C: tl.constexpr,
    KEY_BLOCK_T: tl.constexpr,
    KEY_BLOCK_C: tl.constexpr,
):
    # The query's blocks, then the key's.
    block = tl.program_id(0)
    if HAS_KEY and block >= num_query_blocks:
        _rotate_rows(
            key_ptr,
            key_out_ptr,
            positions_ptr,
            cache_ptr,
            rows_ptr,
            block - num_query_blocks,
            num_tokens,
            num_positions,
            key_stride_t,
            key_stride_h,
            K,
            F,
            CONJUGATE,
            HAS_POSITIONS,
            False,
            KEY_BLOCK_T,
            KEY_BLOCK_C,
        )
    else:
        _rotate_rows(
            query_ptr,
            query_out_ptr,
            positions_ptr,
            cache_ptr,
            rows_ptr,
            block,
            num_tokens,
            num_positions,
            query_stride_t,
            query_stride_h,
            N,
            F,
            CONJUGATE,
            HAS_POSITIONS,
            SAVE_ROWS,
            QUERY_BLOCK_T,
            QUERY_BLOCK_C,
        )


def _blocks(num_heads: int, num_pairs: int, block_pairs: int) -> tuple[int, int]:
    """``(BLOCK_T, BLOCK_C)`` for a tensor of ``num_heads`` rows of
    ``num_pairs`` pairs per token, ``block_pairs`` pairs per program."""
    block_c = min(block_pairs, triton.next_power_of_2(max(num_heads * num_pairs, 1)))
    return block_pairs // block_c, block_c


def _strides(x: torch.Tensor) -> tuple[int, int]:
    # Token and head strides in elements; a size-1 dim's stride is never used.
    return (
        x.stride(0) if x.shape[0] > 1 else 0,
        x.stride(1) if x.shape[1] > 1 else 0,
    )


def whole_pairs(x: torch.Tensor, block_t: int) -> torch.Tensor:
    """``x`` if the kernel can read it as int32 pairs (contiguous rows of
    whole pairs, 4-byte aligned, block offsets within int32), else a
    contiguous copy."""
    stride_t, stride_h = _strides(x)
    span = (block_t - 1) * stride_t + (x.shape[1] - 1) * stride_h + x.shape[2]
    if (
        x.stride(2) == 1
        and stride_t % 2 == 0
        and stride_h % 2 == 0
        and x.data_ptr() % 4 == 0
        and span < 2**31
    ):
        return x
    return x.clone(memory_format=torch.contiguous_format)


def covers(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
) -> bool:
    """CUDA tensors on one device: a bf16 query ``[T, N, R]`` and key
    ``[T, K, R]`` (or None) with R even, any strides; contiguous int64
    ``positions_T`` ``[T]``; a contiguous complex64 ``cache_PF``
    ``[P, R / 2]`` that takes no gradient."""
    if query_TNR.dim() != 3 or positions_T is None:
        return False
    num_tokens, _, rotary_dim = query_TNR.shape
    tensors = [query_TNR, positions_T, cache_PF]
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
        and cache_PF.dtype == torch.complex64
        and cache_PF.dim() == 2
        and cache_PF.shape[1] == rotary_dim // 2
        and cache_PF.is_contiguous()
        and not cache_PF.requires_grad
        and query_TNR.is_cuda
        and all(t.device == query_TNR.device for t in tensors)
    )


def rotate(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
    *,
    conjugate: bool,
    save_rows: bool = False,
) -> list[torch.Tensor]:
    """The query (and key) rotated by each token's cache row (by its
    conjugate if ``conjugate``), contiguous bf16 of the input's shape, then
    with ``save_rows`` the rows, ``[T, R / 2]`` complex64. Without
    ``positions_T``, ``cache_PF`` is the rows: token t rotates by row t."""
    num_tokens, num_heads, rotary_dim = query_TNR.shape
    num_kv_heads = 1 if key_TKR is None else key_TKR.shape[1]
    num_pairs = rotary_dim // 2
    num_warps = 2 if num_heads * num_pairs <= 512 else 4
    block_pairs = num_warps * 32 * _PAIRS_PER_THREAD
    query_block_t, query_block_c = _blocks(num_heads, num_pairs, block_pairs)
    key_block_t, key_block_c = _blocks(num_kv_heads, num_pairs, block_pairs)
    query_TNR = whole_pairs(query_TNR, query_block_t)
    outputs = [torch.empty_like(query_TNR, memory_format=torch.contiguous_format)]
    num_query_blocks = num_key_blocks = 0
    if query_TNR.numel():
        num_query_blocks = triton.cdiv(num_tokens, query_block_t) * triton.cdiv(
            num_heads * num_pairs, query_block_c
        )
    if key_TKR is not None:
        key_TKR = whole_pairs(key_TKR, key_block_t)
        outputs.append(torch.empty_like(key_TKR, memory_format=torch.contiguous_format))
        if key_TKR.numel():
            num_key_blocks = triton.cdiv(num_tokens, key_block_t) * triton.cdiv(
                num_kv_heads * num_pairs, key_block_c
            )
    if save_rows:
        outputs.append(cache_PF.new_empty(num_tokens, num_pairs))
    if num_query_blocks + num_key_blocks:
        key_or_query = query_TNR if key_TKR is None else key_TKR
        _rotate_kernel[(num_query_blocks + num_key_blocks,)](
            query_TNR,
            key_or_query,
            query_TNR if positions_T is None else positions_T,
            torch.view_as_real(cache_PF),
            outputs[0],
            outputs[1 if key_TKR is not None else 0],
            torch.view_as_real(outputs[-1]) if save_rows else outputs[0],
            num_tokens,
            cache_PF.shape[0],
            *(stride // 2 for stride in _strides(query_TNR)),
            *(stride // 2 for stride in _strides(key_or_query)),
            num_query_blocks,
            N=num_heads,
            K=num_kv_heads,
            F=num_pairs,
            HAS_KEY=num_key_blocks > 0,
            CONJUGATE=conjugate,
            HAS_POSITIONS=positions_T is not None,
            SAVE_ROWS=save_rows,
            QUERY_BLOCK_T=query_block_t,
            QUERY_BLOCK_C=query_block_c,
            KEY_BLOCK_T=key_block_t,
            KEY_BLOCK_C=key_block_c,
            num_warps=num_warps,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
            # The positions' device_assert; no other checks.
            debug=True,
            sanitize_overflow=False,
        )
    return outputs
