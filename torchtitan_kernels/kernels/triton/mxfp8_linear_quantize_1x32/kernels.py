# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel of ``mxfp8_linear_quantize_1x32``: the MXFP8 cast of both
orientations and the swizzle of their scales, in one pass over ``x``.

Written in Gluon, Triton's tile language with explicit layouts: the cast is
cheap per element only if each thread holds whole 32-element blocks, along a
row for the rowwise cast and down a column for the colwise one.

Each program loads a 128 x 64 tile of ``x`` with TMA (zeros past ``x``'s rows
and columns) and reads it from shared memory once per orientation:

- rowwise: each thread holds whole 32-column blocks of a row;
- colwise: each thread holds whole 32-row blocks of a column pair.

A block's amax is the max of ``|x|`` in bf16, two elements per instruction
(``max.NaN``: NaN if any element is NaN). Its scale is E8M0 RCEIL: the
smallest ``2^(e - 127) >= amax * float32(1 / 448)``, read off the product's
bits (``e`` is 255 for a NaN or Inf ``amax``). Its elements are ``x *
2^(127 - e)`` in bf16, then cast to float8_e4m3fn rounding to nearest even
and saturating (NaN, 0x7F, throughout a block with ``e = 255``). The bf16
product is exact unless it falls below 2^-126, where e4m3 rounds it to a zero
of the same sign either way, so the bytes are those of the float32 product.
The cast elements go through shared memory to TMA stores: rowwise row-major,
colwise transposed into ``qdata_col_MK``'s ``[K, M_pad]`` row-major storage.

Programs run along K first: the programs in flight read whole rows of ``x``,
which DRAM serves faster than the strided column strips of an M-first order.

An ``x`` TMA can't read (a column stride other than 1, rows or base not
16-byte aligned) is copied contiguous first, as native copies it. The programs
cover ``x`` padded to the swizzled scales' 128-row and 128-column tiles, so a
padding block reads zeros and writes the scale 0 that native's swizzle pads
with; the cast elements are stored for the ``M_pad = ceil(M / 32) * 32`` rows
native returns. Scale ``(r, c)`` of an ``[R, C]`` scale matrix lands at byte
``(r // 128 * C_pad / 4 + c // 4) * 512 + r % 32 * 16 + r % 128 // 32 * 4 +
c % 4`` of the swizzled ``[R_pad, C_pad]`` tensor.
"""

import functools

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# Every launch: no FMA contraction and no flush of subnormals.
_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}

_BLOCK = 32
# The tile each program casts, and its warps.
_BM, _BK, _NUM_WARPS = 128, 64, 4


@gluon.jit
def _abs_max(a, b):
    """Per bf16 half of two int32 words: ``max(|a|, |b|)``, NaN if either is
    NaN. The sign bits are left undefined."""
    return gl.inline_asm_elementwise(
        "max.NaN.xorsign.abs.bf16x2 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _fold_halves(w):
    """``_abs_max`` of a word's two bf16 halves, in both halves."""
    return gl.inline_asm_elementwise(
        "{\n\t.reg .b32 t;\n\tprmt.b32 t, $1, 0, 0x1032;\n\t"
        "max.NaN.xorsign.abs.bf16x2 $0, $1, t;\n\t}",
        "=r,r",
        [w],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _words(x):
    """bf16 ``[R, C]`` -> int32 ``[R, C // 2]``: each pair of elements along
    C as one word, the first in the low half."""
    R: gl.constexpr = x.shape[0]
    C: gl.constexpr = x.shape[1]
    w = gl.inline_asm_elementwise(
        "mov.b32 $0, $2;\n\tmov.b32 $1, $2;",
        "=r,=r,r",
        [x],
        dtype=gl.int32,
        is_pure=True,
        pack=2,
    )
    w, _ = gl.split(gl.reshape(w, [R, C // 2, 2]))
    return w


@gluon.jit
def _e8m0_rceil(amax):
    """``(e, scale)``: the E8M0 RCEIL byte of ``amax`` (fp32, >= 0, NaN for a
    block holding NaN) as int32, and the bf16 bits of ``2^(127 - e)`` the
    elements are multiplied by (NaN for ``e = 255``)."""
    y = amax * (1.0 / 448.0)
    bits = y.to(gl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    # A normal value rounds up when any mantissa bit is set; for a subnormal,
    # E8M0 byte 0 is 2^-127, so only values above it round up to 1.
    round_up = gl.where(exponent == 0, mantissa > 0x400000, mantissa != 0)
    e = gl.where(exponent == 0xFF, 0xFF, exponent + round_up.to(gl.int32))
    # 2^(127 - e) for e <= 253 (a bf16 amax keeps e <= 247).
    scale = gl.where(e == 0xFF, 0x7FC0, (254 - e) << 7)
    return e, scale


@gluon.jit
def _scale_cast_rows(w, s):
    """Two words of element pairs times ``s`` (a bf16 pair), cast to
    float8_e4m3fn: four bytes, in order."""
    return gl.inline_asm_elementwise(
        "{\n\t.reg .b32 a, b;\n\t.reg .b16 lo, hi;\n\t"
        "mul.rn.bf16x2 a, $1, $3;\n\tmul.rn.bf16x2 b, $2, $4;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 lo, a;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 hi, b;\n\t"
        "mov.b32 $0, {lo, hi};\n\t}",
        "=r,r,r,r,r",
        [w, s],
        dtype=gl.int16,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _scale_cast_cols(w, s):
    """Four rows' words (a column pair each) times ``s`` (the pair's bf16
    scales), cast to float8_e4m3fn and transposed: the four rows of the first
    column, then of the second."""
    return gl.inline_asm_elementwise(
        "{\n\t.reg .b32 a0, a1, a2, a3, p, q;\n\t.reg .b16 h0, h1, h2, h3;\n\t"
        "mul.rn.bf16x2 a0, $2, $6;\n\tmul.rn.bf16x2 a1, $3, $6;\n\t"
        "mul.rn.bf16x2 a2, $4, $6;\n\tmul.rn.bf16x2 a3, $5, $6;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h0, a0;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h1, a1;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h2, a2;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h3, a3;\n\t"
        "mov.b32 p, {h0, h1};\n\tmov.b32 q, {h2, h3};\n\t"
        "prmt.b32 $0, p, q, 0x6420;\n\tprmt.b32 $1, p, q, 0x7531;\n\t}",
        "=r,=r,r,r,r,r,r,r,r,r",
        [w, s],
        dtype=gl.int16,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _cast_rows(x):
    """Rowwise cast of bf16 ``x`` ``[R, C]`` (each thread holding whole
    32-column blocks): the elements as byte pairs, int16 ``[R, C // 2]``, and
    the E8M0 bytes ``[R, C // 32]``."""
    R: gl.constexpr = x.shape[0]
    C: gl.constexpr = x.shape[1]
    w = gl.reshape(_words(x), [R, C // 32, 16])
    m = _fold_halves(gl.reduce(w, 2, _abs_max))
    e, s = _e8m0_rceil(((m << 16) & 0x7FFFFFFF).to(gl.float32, bitcast=True))
    q = _scale_cast_rows(w, gl.expand_dims(s * 0x10001, 2))
    return gl.reshape(q, [R, C // 2]), e


@gluon.jit
def _cast_cols(x):
    """Colwise cast of bf16 ``x`` ``[R, C]`` (each thread holding whole
    32-row blocks of a column pair): the elements transposed, as byte pairs
    along R, int16 ``[C, R // 2]``, and the E8M0 bytes ``[R // 32, C]``."""
    R: gl.constexpr = x.shape[0]
    C: gl.constexpr = x.shape[1]
    w = gl.reshape(_words(x), [R // 32, 32, C // 2])
    m = gl.reduce(w, 1, _abs_max)
    e0, s0 = _e8m0_rceil(((m << 16) & 0x7FFFFFFF).to(gl.float32, bitcast=True))
    e1, s1 = _e8m0_rceil((m & 0x7FFF0000).to(gl.float32, bitcast=True))
    q = _scale_cast_cols(w, gl.expand_dims(s0 | (s1 << 16), 1))
    # q[b, 4 g + 2 h + l, c]: rows 32 b + 4 g + 2 l (+1) of column 2 c + h.
    q = gl.reshape(q, [R // 32, 8, 2, 2, C // 2])
    q = gl.reshape(gl.permute(q, [4, 2, 0, 1, 3]), [C, R // 2])
    return q, gl.reshape(gl.join(e0, e1), [R // 32, C])


@gluon.constexpr_function
def _as_int16(layout):
    """``layout`` (a float8 tile's) for the same bytes as int16 pairs."""
    return gl.NVMMASharedLayout(
        swizzle_byte_width=layout.swizzle_byte_width, element_bitwidth=16, rank=2
    )


@gluon.jit
def _swizzled(r, c, C_PAD):
    """Byte offset of scale ``(r, c)`` in the swizzled layout."""
    tile = (r // 128) * (C_PAD // 4) + c // 4
    return tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4


@gluon.jit
def _cast_kernel(
    X,
    Q_ROW,
    Q_COL,
    S_ROW,
    S_COL,
    M_PAD,
    TILES_K,
    ROWWISE: gl.constexpr,
    COLWISE: gl.constexpr,
    ROW_C_PAD: gl.constexpr,
    BM: gl.constexpr,
    BK: gl.constexpr,
):
    NW: gl.constexpr = gl.num_warps()
    pid = gl.program_id(0)
    pid_k = pid % TILES_K
    pid_m = pid // TILES_K
    m0 = pid_m * BM
    k0 = pid_k * BK
    x_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], X.layout)
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, BM * BK * 2)
    # Zeros past x's rows and columns.
    tma.async_load(X, [m0, k0], bar, x_smem)
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)
    if ROWWISE:
        NB: gl.constexpr = BK // 32
        ROW_LAYOUT: gl.constexpr = gl.BlockedLayout(
            [1, 32], [32 // NB, NB], [NW, 1], [1, 0]
        )
        q, e = _cast_rows(x_smem.load(ROW_LAYOUT))
        q_smem = gl.allocate_shared_memory(gl.float8e4nv, [BM, BK], Q_ROW.layout)
        q_smem.reinterpret(gl.int16, [BM, BK // 2], _as_int16(Q_ROW.layout)).store(q)
        fence_async_shared()
        tma.async_store(Q_ROW, [m0, k0], q_smem)  # clipped to [M_pad, K]
        rows = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, e.type.layout))
        blocks = pid_k * NB + gl.arange(0, NB, layout=gl.SliceLayout(0, e.type.layout))
        offsets = _swizzled(
            gl.expand_dims(rows, 1).to(gl.int64), gl.expand_dims(blocks, 0), ROW_C_PAD
        )
        gl.store(S_ROW + offsets, e.to(gl.uint8))
    if COLWISE:
        MB: gl.constexpr = BM // 32
        COL_LAYOUT: gl.constexpr = gl.BlockedLayout([32, 2], [1, 32], [NW, 1], [1, 0])
        q, e = _cast_cols(x_smem.load(COL_LAYOUT))
        q_smem = gl.allocate_shared_memory(gl.float8e4nv, [BK, BM], Q_COL.layout)
        q_smem.reinterpret(gl.int16, [BK, BM // 2], _as_int16(Q_COL.layout)).store(q)
        fence_async_shared()
        # qdata_col_MK's storage, [K, M_pad] row-major; clipped.
        tma.async_store(Q_COL, [k0, m0], q_smem)
        # Column k's row block i: scale (k, i) of [K, M_pad / 32].
        col_c_pad = gl.cdiv(M_PAD, 128) * 4
        blocks = pid_m * MB + gl.arange(0, MB, layout=gl.SliceLayout(1, e.type.layout))
        cols = k0 + gl.arange(0, BK, layout=gl.SliceLayout(0, e.type.layout))
        offsets = _swizzled(
            gl.expand_dims(cols, 0).to(gl.int64), gl.expand_dims(blocks, 1), col_c_pad
        )
        gl.store(S_COL + offsets, e.to(gl.uint8))
    tma.store_wait(0)


def covers(x_MK: torch.Tensor, rowwise: bool, colwise: bool) -> bool:
    """Whether the kernel takes these inputs: a bf16 CUDA ``[M, K]`` (any
    strides) with M >= 1 and K a positive multiple of 32, and at least one
    orientation."""
    return (
        x_MK.dim() == 2
        and x_MK.is_cuda
        and x_MK.dtype == torch.bfloat16
        and x_MK.shape[0] >= 1
        and x_MK.shape[1] >= _BLOCK
        and x_MK.shape[1] % _BLOCK == 0
        and (rowwise or colwise)
    )


def cast_outputs(
    x_MK: torch.Tensor, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The four outputs, allocated as native returns them: an orientation not
    requested gives empty tensors."""
    m, k = x_MK.shape
    m_pad = triton.cdiv(m, _BLOCK) * _BLOCK
    r_pad = triton.cdiv(m_pad, 128) * 128
    k_pad = triton.cdiv(k, 128) * 128
    fp8, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    device = {"device": x_MK.device}
    if rowwise:
        q_row = torch.empty(m_pad, k, dtype=fp8, **device)
        s_row = torch.empty(r_pad, k_pad // _BLOCK, dtype=e8m0, **device)
    else:
        q_row = torch.empty(0, dtype=fp8, **device)
        s_row = torch.empty(0, dtype=e8m0, **device)
    if colwise:
        q_col = torch.empty_strided((m_pad, k), (1, m_pad), dtype=fp8, **device)
        s_col = torch.empty(k_pad, r_pad // _BLOCK, dtype=e8m0, **device)
    else:
        q_col = torch.empty(0, dtype=fp8, **device)
        s_col = torch.empty(0, dtype=e8m0, **device)
    return q_row, q_col, s_row, s_col


def _tma_ready(x_MK: torch.Tensor) -> bool:
    """Whether a TMA descriptor can read ``x``: unit column stride, 16-byte
    aligned rows and base."""
    return (
        x_MK.stride(1) == 1
        and x_MK.stride(0) * x_MK.element_size() % 16 == 0
        and x_MK.data_ptr() % 16 == 0
    )


@functools.cache
def _smem_layout(block: tuple[int, int], dtype: gl.dtype) -> gl.NVMMASharedLayout:
    return gl.NVMMASharedLayout.get_default_for(list(block), dtype)


def _descriptor(
    t: torch.Tensor, shape: list[int], row_stride: int, block: tuple[int, int]
) -> TensorDescriptor:
    dtype = gl.bfloat16 if t.dtype == torch.bfloat16 else gl.float8e4nv
    return TensorDescriptor(
        t, shape, [row_stride, 1], list(block), _smem_layout(block, dtype)
    )


def cast(
    x_MK: torch.Tensor, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(qdata_row_MK, qdata_col_MK, scale_row, scale_col)``, as native returns
    them."""
    if not _tma_ready(x_MK):
        # Native copies a non-contiguous x too; the values don't change.
        x_MK = x_MK.clone(memory_format=torch.contiguous_format)
    m, k = x_MK.shape
    m_pad = triton.cdiv(m, _BLOCK) * _BLOCK
    r_pad = triton.cdiv(m_pad, 128) * 128
    k_pad = triton.cdiv(k, 128) * 128
    outputs = cast_outputs(x_MK, rowwise, colwise)
    q_row, q_col, s_row, s_col = outputs
    x_desc = _descriptor(x_MK, [m, k], x_MK.stride(0), (_BM, _BK))
    # An orientation not requested passes None for its outputs.
    q_row_desc = s_row_ptr = q_col_desc = s_col_ptr = None
    if rowwise:
        q_row_desc = _descriptor(q_row, [m_pad, k], k, (_BM, _BK))
        s_row_ptr = s_row.view(torch.uint8)
    if colwise:
        q_col_desc = _descriptor(q_col.t(), [k, m_pad], m_pad, (_BK, _BM))
        s_col_ptr = s_col.view(torch.uint8)
    tiles_k = k_pad // _BK
    _cast_kernel[(tiles_k * (r_pad // _BM),)](
        x_desc,
        q_row_desc,
        q_col_desc,
        s_row_ptr,
        s_col_ptr,
        m_pad,
        tiles_k,
        ROWWISE=rowwise,
        COLWISE=colwise,
        ROW_C_PAD=k_pad // _BLOCK,
        BM=_BM,
        BK=_BK,
        num_warps=_NUM_WARPS,
        **_OPTIONS,
    )
    return outputs
