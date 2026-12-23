# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``partial_rope``, bitwise with its native reference.

Dims: T tokens, H heads (N for the query, K for the key), D head dim, R rotary
channels (the first R of each head), F = R / 2, U = D - R. Column j < F of a
head and its partner j + F rotate together by token t's cos/sin values for
column j: the cache row at ``positions[t]`` (text positions, ``[T]``), or with
multimodal positions (``[T, 3]``) at the temporal, height or width position,
as ``mrope_section`` assigns column j (``MRoPE``: columns ``3 i + 1`` of the
first ``mrope_section[1]`` take the height's, ``3 i + 2`` of the first
``mrope_section[2]`` the width's, every other one the temporal's; j + F the
same as j). The other U columns are copied.

Native computes the rotation in fp32 with each op rounded (no fma) and casts
to bf16, then concatenates the copied columns; its backward, from autograd,
adds the zero padded gradients of the two slices of each head, so every
column of the gradient gets a ``+ 0.0`` (a -0 becomes +0), the rotated
ones after their cast to bf16. Per pair, with x (or the output gradient g)
widened to fp32 and the cache values ``c = cos[j]``, ``c' = cos[j + F]``,
``s = sin[j]``, ``s' = sin[j + F]``:

    forward:   out[j]     = x[j] * c + (-x[j + F]) * s
               out[j + F] = x[j + F] * c' + x[j] * s'
               out[R:]    = x[R:]  (the bits)
    backward:  dx[j]      = bf16((g[j + F] * s' + 0.0) + g[j] * c) + 0.0
               dx[j + F]  = bf16((-(g[j] * s) + 0.0) + g[j + F] * c') + 0.0
               dx[R:]     = g[R:] + 0.0

each cast once to bf16 (round to nearest even).

One launch rotates the query and the key (the query's programs, then the
key's), forward and backward. A program takes BLOCK_T tokens by BLOCK_H
heads: it loads each token's cache values once, then the heads' two rotary
halves and their copied columns (16-byte vectors), and stores whole rows.
Offsets are int32 within a program, from its first token's int64 offset, so
any size runs.

Positions are checked on the device as eager indexing checks them: a
negative position counts from the cache's end, and one outside ``[-P, P)``
stops the program with a device-side assert.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

# Launch shape: a program takes BLOCK_H heads (the largest power of 2
# dividing the head count, up to 16) of BLOCK_T tokens: 16 rows with 16 heads
# or with 8 of a larger head count (Qwen3.5 27B's 24 query heads), else 8; 2
# warps. The best of a sweep of rules (rows of each tensor, warps, heads per
# step, heads per program) over every model's layout at 16 to 256k tokens.
# The bits don't depend on it.
_MAX_HEADS = 16
_WARPS = 2


@triton.jit
def _rows(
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
    D: tl.constexpr,
    R: tl.constexpr,
    MULTIMODAL: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    CU: tl.constexpr,
):
    # Block ``block`` of one tensor: BLOCK_T tokens by BLOCK_H heads (which
    # divides H); consecutive blocks take a token block's heads in order.
    F: tl.constexpr = R // 2
    FP: tl.constexpr = triton.next_power_of_2(F)
    U: tl.constexpr = D - R
    first = (block // (H // BLOCK_H)).to(tl.int64) * BLOCK_T
    h_first = (block % (H // BLOCK_H)) * BLOCK_H
    tokens = tl.arange(0, BLOCK_T)[:, None, None]
    heads = tl.arange(0, BLOCK_H)[None, :, None]
    j = tl.arange(0, FP)[None, None, :]
    ju = tl.arange(0, CU)[None, None, :]
    token_mask = tokens < num_tokens - first
    rot_mask = token_mask
    if FP != F:
        rot_mask = rot_mask & (j < F)
    x_block = x_ptr + first * stride_t
    out_block = out_ptr + first * (H * D)
    if MULTIMODAL:
        # column j's position: height (1) for 3 i + 1 < 3 HEIGHT, width (2)
        # for 3 i + 2 < 3 WIDTH, else temporal (0)
        src = tl.where(
            (j % 3 == 1) & (j < 3 * HEIGHT),
            1,
            tl.where((j % 3 == 2) & (j < 3 * WIDTH), 2, 0),
        )
        positions = tl.load(
            positions_ptr + (first + tokens) * 3 + src, mask=rot_mask, other=0
        )
    else:
        positions = tl.load(positions_ptr + first + tokens, mask=token_mask, other=0)
    positions = tl.where(positions < 0, positions + num_positions, positions)
    tl.device_assert(
        ((positions >= 0) & (positions < num_positions)) | ~rot_mask,
        "partial_rope: position out of range",
    )
    row = cache_ptr + positions * (2 * R) + j
    c1 = tl.load(row, mask=rot_mask)
    c2 = tl.load(row + F, mask=rot_mask)
    s1 = tl.load(row + R, mask=rot_mask)
    s2 = tl.load(row + (R + F), mask=rot_mask)
    mask = rot_mask
    offsets = tokens * stride_t + (h_first + heads) * stride_h
    out_offsets = tokens * (H * D) + (h_first + heads) * D
    x1 = tl.load(x_block + offsets + j, mask=mask).to(tl.float32)
    x2 = tl.load(x_block + offsets + F + j, mask=mask).to(tl.float32)
    if BACKWARD:
        out1 = (x2 * s2 + 0.0) + x1 * c1
        out2 = (-(x1 * s1) + 0.0) + x2 * c2
        # the slices' zero-padded gradients, added after the cast
        out1 = out1.to(tl.bfloat16).to(tl.float32) + 0.0
        out2 = out2.to(tl.bfloat16).to(tl.float32) + 0.0
    else:
        out1 = x1 * c1 + (-x2) * s1
        out2 = x2 * c2 + x1 * s2
    tl.store(out_block + out_offsets + j, out1.to(tl.bfloat16), mask=mask)
    tl.store(out_block + out_offsets + F + j, out2.to(tl.bfloat16), mask=mask)
    # The other U columns: copied (forward), or + 0.0 (backward).
    for k in tl.static_range(U // CU):
        col = R + k * CU + ju
        u = tl.load(x_block + offsets + col, mask=token_mask)
        if BACKWARD:
            u = (u.to(tl.float32) + 0.0).to(tl.bfloat16)
        tl.store(out_block + out_offsets + col, u, mask=token_mask)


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
    D: tl.constexpr,
    R: tl.constexpr,
    MULTIMODAL: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BACKWARD: tl.constexpr,
    QUERY_BLOCK_T: tl.constexpr,
    QUERY_BLOCK_H: tl.constexpr,
    KEY_BLOCK_T: tl.constexpr,
    KEY_BLOCK_H: tl.constexpr,
    CU: tl.constexpr,
):
    # The query's blocks, then the key's.
    block = tl.program_id(0)
    if block >= num_query_blocks:
        _rows(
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
            D,
            R,
            MULTIMODAL,
            HEIGHT,
            WIDTH,
            BACKWARD,
            KEY_BLOCK_T,
            KEY_BLOCK_H,
            CU,
        )
    else:
        _rows(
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
            D,
            R,
            MULTIMODAL,
            HEIGHT,
            WIDTH,
            BACKWARD,
            QUERY_BLOCK_T,
            QUERY_BLOCK_H,
            CU,
        )


def _blocks(num_heads: int) -> tuple[int, int]:
    """``(BLOCK_T, BLOCK_H)``: a program's tokens and heads."""
    block_h = min(num_heads & -num_heads, _MAX_HEADS)
    rows = 16 if block_h == 16 or num_heads > block_h >= 8 else 8
    return rows // block_h, block_h


def _strides(x: torch.Tensor) -> tuple[int, int]:
    return (
        x.stride(0) if x.shape[0] > 1 else 0,
        x.stride(1) if x.shape[1] > 1 else 0,
    )


def in_place(x: torch.Tensor, block_t: int) -> torch.Tensor:
    stride_t, stride_h = _strides(x)
    span = (block_t - 1) * stride_t + (x.shape[1] - 1) * stride_h + x.shape[2]
    if x.stride(2) == 1 and span < 2**31:
        return x
    return x.clone(memory_format=torch.contiguous_format)


def _copy_width(u: int) -> int:
    # the copied columns per load: the largest power of 2 dividing U, up to 64
    return min(u & -u, 64) if u else 1


def covers(query_TND, key_TKD, positions, cache_PC, mrope_section) -> bool:
    """CUDA tensors on one device: a bf16 query ``[T, N, D]`` and key ``[T,
    K, D]``, any strides; contiguous int64 positions ``[T]`` or ``[T, 3]``; a
    contiguous fp32 ``cache_PC`` ``[P, 2 R]`` that takes no gradient, R even
    and at most D; with multimodal positions, an ``mrope_section`` whose
    height and width columns (``3 i + 1``, ``3 i + 2``) are below R / 2, as
    native's indexing needs."""
    if positions is None or query_TND.dim() != 3 or key_TKD.dim() != 3:
        return False
    num_tokens, _, head_dim = query_TND.shape
    if cache_PC.dim() != 2 or cache_PC.shape[1] % 4:
        return False
    rotary_dim = cache_PC.shape[1] // 2
    half = rotary_dim // 2
    if positions.dim() == 2:
        if positions.shape[1] != 3 or len(mrope_section) != 3:
            return False
        height, width = mrope_section[1], mrope_section[2]
        if (height and 3 * height - 2 >= half) or (width and 3 * width - 1 >= half):
            return False
    elif positions.dim() != 1:
        return False
    tensors = [query_TND, key_TKD, positions, cache_PC]
    return (
        query_TND.dtype == torch.bfloat16
        and key_TKD.dtype == torch.bfloat16
        and key_TKD.shape[0] == num_tokens
        and key_TKD.shape[2] == head_dim
        and 0 < rotary_dim <= head_dim
        and positions.dtype == torch.int64
        and positions.shape[0] == num_tokens
        and positions.is_contiguous()
        and cache_PC.dtype == torch.float32
        and cache_PC.is_contiguous()
        and not cache_PC.requires_grad
        and query_TND.is_cuda
        and all(t.device == query_TND.device for t in tensors)
    )


def rotate(
    query_TND: torch.Tensor,
    key_TKD: torch.Tensor,
    positions: torch.Tensor,
    cache_PC: torch.Tensor,
    *,
    mrope_section: Sequence[int],
    backward: bool,
) -> list[torch.Tensor]:
    """The query and key rotated by each token's cache values (forward), or
    their gradients from those of the outputs (``backward``), contiguous
    bf16 of the input's shape."""
    num_tokens, num_heads, head_dim = query_TND.shape
    num_kv_heads = key_TKD.shape[1]
    rotary_dim = cache_PC.shape[1] // 2
    query_block_t, query_block_h = _blocks(num_heads)
    key_block_t, key_block_h = _blocks(num_kv_heads)
    query_TND = in_place(query_TND, query_block_t)
    key_TKD = in_place(key_TKD, key_block_t)
    outputs = [
        torch.empty(query_TND.shape, device=query_TND.device, dtype=query_TND.dtype),
        torch.empty(key_TKD.shape, device=key_TKD.device, dtype=key_TKD.dtype),
    ]
    # (plain integer ceil divisions: triton.cdiv costs a JIT call each)
    num_query_blocks = -(-num_tokens // query_block_t) * -(-num_heads // query_block_h)
    num_key_blocks = -(-num_tokens // key_block_t) * -(-num_kv_heads // key_block_h)
    args = (
        query_TND,
        key_TKD,
        positions,
        cache_PC,
        outputs[0],
        outputs[1],
        num_tokens,
        cache_PC.shape[0],
        *_strides(query_TND),
        *_strides(key_TKD),
        num_query_blocks,
        num_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        positions.dim() == 2,
        mrope_section[1],
        mrope_section[2],
        backward,
        query_block_t,
        query_block_h,
        key_block_t,
        key_block_h,
        _copy_width(head_dim - rotary_dim),
    )
    _launch(num_query_blocks + num_key_blocks, args)
    return outputs


# _rotate_kernel compiled by device and its arguments' specialization: each
# tensor's 16-byte alignment, each integer's 1, multiple of 16 and 32-bit
# flags, and the constants.
_COMPILED: dict[tuple, triton.compiler.CompiledKernel] = {}
_RUNTIME_ARGS = 13  # the kernel's arguments before its constants


def _specialization(args: tuple) -> tuple:
    # args[:4]: the inputs (the outputs are fresh, aligned); args[6:13]: ints
    return (
        *(t.data_ptr() % 16 == 0 for t in args[:4]),
        *((a == 1, a % 16 == 0, -(2**31) <= a < 2**31) for a in args[6:13]),
        *args[_RUNTIME_ARGS:],
    )


def _launch(num_blocks: int, args: tuple) -> None:
    """Launch ``_rotate_kernel`` on ``num_blocks`` programs.

    A ``JITFunction`` launch specializes its arguments on every call: about
    20 us more host time than launching the compiled kernel, longer than the
    kernel takes on the GPU at RL's token counts. So the launch after the
    first with the same specialization is the compiled kernel's, as
    ``JITFunction.run`` does after its lookup.
    """
    device = torch.cuda.current_device()
    key = (device, *_specialization(args))
    compiled = _COMPILED.get(key)
    # With a launch hook (a profiler's), JITFunction.run's path, which builds
    # the launch metadata the hook reads.
    hooked = (
        knobs.runtime.launch_enter_hook.calls or knobs.runtime.launch_exit_hook.calls
    )
    if compiled is None or hooked:
        _COMPILED[key] = _rotate_kernel[(num_blocks,)](
            *args,
            num_warps=_WARPS,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
            # The positions' device_assert; no other checks.
            debug=True,
            sanitize_overflow=False,
        )
        return
    # TODO: CompiledKernel's launcher signature and HookChain.calls are
    # Triton-internal; a public low-overhead launch API in Triton would
    # replace them.
    compiled.run(
        num_blocks,
        1,
        1,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,  # no launch metadata or hooks
        None,
        None,
        *args,
    )
