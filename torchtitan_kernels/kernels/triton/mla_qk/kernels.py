# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``mla_qk``, bitwise with its native reference.

Dims: T tokens, H heads, N nope and R rope columns per query head, K = N + R,
F = R / 2 pairs. Token t's query is H rows of K bf16, each row contiguous, at
any token and head strides; its rope key is one row of R bf16 at any token
stride (the last R columns of wkv_a's wider rows, as the models pass it).

One launch writes the query and the key, forward and backward. Each bf16
pair is loaded and stored as one int32 (four pairs per 16-byte access), and
each complex64 cache entry is loaded as one int64:

- the N nope columns of each row are copied;
- each rope pair ``(x[2j], x[2j + 1])`` of the query and the key rotates by
  ``cache_PF[positions_T[t], j] = c + i s``, in fp32, as eager CUDA's complex
  multiply (``c10::complex``) compiles::

      out[2j]     = fma(x[2j], c, -(x[2j + 1] * s))
      out[2j + 1] = fma(x[2j + 1], c, x[2j] * s)

  each rounded once to bf16 (round to nearest even). The backward rotates
  the output gradients by the conjugate (``-s``), as eager's
  ``grad * cache.conj()``.

The arithmetic is ``kernels/triton/complex_rope``'s, in the same order.

Positions are checked on the device as eager indexing checks them: a
negative position counts from the cache's end, and one outside ``[-P, P)``
stops the program with a device-side assert. Without positions, token t
takes the cache's row t.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

# Query rows (one head of one token) per program, and warps per program: a
# thread loads four 16-byte vectors of nope columns and two of rope pairs. A
# program takes BLOCK_T tokens by BLOCK_H heads, whole tokens when H fits.
# Of the shapes swept (16 to 128 rows, 1 to 8 warps), all are within 1% of
# each other from 64k tokens; right after GEMMs, 16 rows on 2 warps is 8%
# faster than 32 on 4 at 16k tokens with 16 heads.
_ROWS = 16
_NUM_WARPS = 2


@triton.jit
def _bf16x2(lo, hi):
    # (bf16(lo), bf16(hi)) as one int32, lo in the low half: each rounded to
    # nearest even, as .to(tl.bfloat16) rounds it (cvt.rn.bf16.f32).
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,r,r",
        [lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _rotate(pairs, c, s):
    # Each int32 bf16 pair rotated by c + i s. A bf16 is the high half of the
    # fp32 of the same value; x[2j] is the pair's low half (little endian).
    x0 = (pairs << 16).to(tl.float32, bitcast=True)
    x1 = (pairs & -65536).to(tl.float32, bitcast=True)
    return _bf16x2(tl.fma(x0, c, -(x1 * s)), tl.fma(x1, c, x0 * s))


@triton.jit
def _both(a, b):
    # a & b, where None is all true.
    if a is None:
        mask = b
    elif b is None:
        mask = a
    else:
        mask = a & b
    return mask


@triton.jit
def _mla_qk_kernel(
    q_ptr,
    k_ptr,
    positions_ptr,
    cache_ptr,
    q_out_ptr,
    k_out_ptr,
    num_tokens,
    num_positions,
    q_stride_t,
    q_stride_h,
    k_stride_t,
    H: tl.constexpr,
    NOPE: tl.constexpr,
    F: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    F_BLOCK: tl.constexpr,
    Q_CONTIGUOUS: tl.constexpr,
    CONJUGATE: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Block ``block``: BLOCK_T tokens by BLOCK_H heads. Strides and widths
    # are in int32 (bf16 pairs): NOPE = N / 2 words and F rope pairs per row.
    # Offsets are int32 relative to the block's first token (int64).
    HEAD_BLOCKS: tl.constexpr = (H + BLOCK_H - 1) // BLOCK_H
    ROW: tl.constexpr = NOPE + F  # an output row
    block = tl.program_id(0)
    if HEAD_BLOCKS == 1:
        first = block.to(tl.int64) * BLOCK_T
        h0 = 0
    else:
        first = (block // HEAD_BLOCKS).to(tl.int64) * BLOCK_T
        h0 = (block % HEAD_BLOCKS) * BLOCK_H
    if Q_CONTIGUOUS:
        q_stride_t = H * ROW
        q_stride_h = ROW
    # A last block past the final token repeats it rather than masking: its
    # extra lanes store the same values to the same addresses.
    if BLOCK_T == 1:
        tokens = tl.arange(0, 1)
    else:
        last = tl.minimum(num_tokens - 1 - first, BLOCK_T - 1).to(tl.int32)
        tokens = tl.minimum(tl.arange(0, BLOCK_T), last)
    heads = h0 + tl.arange(0, BLOCK_H)
    pair_cols = tl.arange(0, F_BLOCK)
    # Masks only for head counts and widths that aren't powers of 2, and for
    # the key past the first head block.
    head_mask = (heads < H)[None, :, None] if H % BLOCK_H != 0 else None
    pair_mask = (pair_cols < F)[None, :] if F_BLOCK != F else None
    pe_mask = _both(head_mask, None if pair_mask is None else pair_mask[:, None, :])
    key_mask = _both(pair_mask, h0 == 0) if HEAD_BLOCKS > 1 else pair_mask
    int32 = tl.pointer_type(tl.int32)
    q = q_ptr.to(int32) + first * q_stride_t
    q_rows = tokens[:, None, None] * q_stride_t + heads[None, :, None] * q_stride_h
    q_out = q_out_ptr.to(int32) + first * (H * ROW)
    out_rows = tokens[:, None, None] * (H * ROW) + heads[None, :, None] * ROW
    # Every input load is issued before the position and the cache row it
    # selects (a dependent load); the position check's barrier keeps them
    # there.
    if NOPE > 0:
        nope_cols = tl.arange(0, NOPE_BLOCK)
        nope_mask = head_mask
        if NOPE_BLOCK != NOPE:
            nope_mask = _both(nope_mask, (nope_cols < NOPE)[None, None, :])
        nope = tl.load(q + q_rows + nope_cols[None, None, :], mask=nope_mask)
    pe = tl.load(q + q_rows + NOPE + pair_cols[None, None, :], mask=pe_mask)
    k = k_ptr.to(int32) + first * k_stride_t
    k_pe = tl.load(k + tokens[:, None] * k_stride_t + pair_cols[None, :], mask=key_mask)
    if HAS_POSITIONS:
        positions = tl.load(positions_ptr + first + tokens)
        positions = tl.where(positions < 0, positions + num_positions, positions)
        tl.device_assert(
            (positions >= 0) & (positions < num_positions),
            "mla_qk: position out of range",
        )
    else:
        positions = first + tokens
    int64 = tl.pointer_type(tl.int64)
    rotations = tl.load(
        cache_ptr.to(int64) + positions[:, None] * F + pair_cols[None, :],
        mask=pair_mask,
    )
    c = rotations.to(tl.int32).to(tl.float32, bitcast=True)
    s = (rotations >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    if CONJUGATE:
        s = -s
    if NOPE > 0:
        tl.store(q_out + out_rows + nope_cols[None, None, :], nope, mask=nope_mask)
    tl.store(
        q_out + out_rows + NOPE + pair_cols[None, None, :],
        _rotate(pe, c[:, None, :], s[:, None, :]),
        mask=pe_mask,
    )
    k_out = k_out_ptr.to(int32) + first * F
    tl.store(
        k_out + tokens[:, None] * F + pair_cols[None, :],
        _rotate(k_pe, c, s),
        mask=key_mask,
    )


def _blocks(num_heads: int) -> tuple[int, int]:
    """``(BLOCK_T, BLOCK_H)``: whole tokens per program when a token's heads
    fit in ``_ROWS`` rows, else ``_ROWS`` heads of one token."""
    block_h = min(_ROWS, triton.next_power_of_2(max(num_heads, 1)))
    return _ROWS // block_h, block_h


def whole_pairs(x: torch.Tensor, block_t: int) -> torch.Tensor:
    """``x`` if the kernel can read it as int32 pairs (unit last stride, even
    other strides, 4-byte aligned, a block's offsets within int32), else a
    contiguous copy. ``x`` is ``[T, H, K]`` or ``[T, R]``."""
    strides = [s if n > 1 else 0 for n, s in zip(x.shape[:-1], x.stride()[:-1])]
    span = (block_t - 1) * strides[0] + sum(
        (n - 1) * s for n, s in zip(x.shape[1:-1], strides[1:])
    )
    if (
        (x.stride(-1) == 1 or x.shape[-1] == 1)
        and all(s % 2 == 0 for s in strides)
        and x.data_ptr() % 4 == 0
        and span + x.shape[-1] < 2**31
    ):
        return x
    return x.clone(memory_format=torch.contiguous_format)


def covers(
    q_THK: torch.Tensor,
    k_pe_TR: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
) -> bool:
    """CUDA tensors on one device: a bf16 query ``[T, H, N + R]`` and rope
    key ``[T, R]``, any strides, with H > 0, N and R even and R > 0;
    contiguous int64 ``positions_T`` ``[T]``, or None with T at most P; a
    contiguous complex64 ``cache_PF`` ``[P, R / 2]`` that takes no
    gradient."""
    if q_THK.dim() != 3 or k_pe_TR.dim() != 2:
        return False
    num_tokens, num_heads, head_dim = q_THK.shape
    rope_dim = k_pe_TR.shape[1]
    tensors = [q_THK, k_pe_TR, cache_PF]
    if positions_T is None:
        if cache_PF.dim() != 2 or num_tokens > cache_PF.shape[0]:
            return False
    else:
        if (
            positions_T.dtype != torch.int64
            or positions_T.shape != (num_tokens,)
            or not positions_T.is_contiguous()
        ):
            return False
        tensors.append(positions_T)
    return (
        q_THK.dtype == torch.bfloat16
        and k_pe_TR.dtype == torch.bfloat16
        and k_pe_TR.shape[0] == num_tokens
        and num_heads > 0
        and 0 < rope_dim <= head_dim
        and rope_dim % 2 == 0
        and head_dim % 2 == 0
        and cache_PF.dtype == torch.complex64
        and cache_PF.dim() == 2
        and cache_PF.shape[1] == rope_dim // 2
        and cache_PF.is_contiguous()
        and cache_PF.numel() < 2**31
        and not cache_PF.requires_grad
        and q_THK.is_cuda
        and all(t.device == q_THK.device for t in tensors)
    )


def mla_qk(
    q_THK: torch.Tensor,
    k_pe_TR: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
    *,
    conjugate: bool,
    key_shape: tuple[int, ...],
) -> list[torch.Tensor]:
    """The query with its rope columns rotated (by each token's cache row, or
    its conjugate if ``conjugate``), contiguous ``[T, H, K]``, and the rotated
    key, contiguous of ``key_shape`` (``[T, R]`` or ``[T, 1, R]``). Without
    ``positions_T`` token t takes row t."""
    num_tokens, num_heads, head_dim = q_THK.shape
    rope_dim = k_pe_TR.shape[1]
    num_pairs = rope_dim // 2
    nope = (head_dim - rope_dim) // 2
    block_t, block_h = _blocks(num_heads)
    q_THK = whole_pairs(q_THK, block_t)
    k_pe_TR = whole_pairs(k_pe_TR, block_t)
    q_out = torch.empty_like(q_THK, memory_format=torch.contiguous_format)
    k_out = k_pe_TR.new_empty(key_shape)
    if num_tokens == 0:
        return [q_out, k_out]
    num_blocks = triton.cdiv(num_tokens, block_t) * triton.cdiv(num_heads, block_h)
    q_stride_t, q_stride_h = (
        s if n > 1 else 0 for n, s in zip(q_THK.shape[:2], q_THK.stride()[:2])
    )
    k_stride_t = k_pe_TR.stride(0) if num_tokens > 1 else 0
    _mla_qk_kernel[(num_blocks,)](
        q_THK,
        k_pe_TR,
        q_THK if positions_T is None else positions_T,
        torch.view_as_real(cache_PF),
        q_out,
        k_out,
        num_tokens,
        cache_PF.shape[0],
        q_stride_t // 2,
        q_stride_h // 2,
        k_stride_t // 2,
        H=num_heads,
        NOPE=nope,
        F=num_pairs,
        NOPE_BLOCK=triton.next_power_of_2(nope) if nope else 0,
        F_BLOCK=triton.next_power_of_2(num_pairs),
        Q_CONTIGUOUS=q_THK.is_contiguous(),
        CONJUGATE=conjugate,
        HAS_POSITIONS=positions_T is not None,
        BLOCK_T=block_t,
        BLOCK_H=block_h,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
        enable_reflect_ftz=False,
        # The positions' device_assert; no other checks.
        debug=True,
        sanitize_overflow=False,
    )
    return [q_out, k_out]
