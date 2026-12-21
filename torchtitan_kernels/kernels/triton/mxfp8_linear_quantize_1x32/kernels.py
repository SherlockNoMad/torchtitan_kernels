# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel of ``mxfp8_linear_quantize_1x32``: the MXFP8 cast of both
orientations and the swizzle of their scales, in one pass over ``x``.

Each program loads a 32-row tile of ``x`` with TMA (zeros past ``x``'s rows
and columns; 128 columns, or 64 for both orientations) and casts it:

- rowwise: each row's 32-column blocks, stored with TMA;
- colwise: each column's 32-row block, stored column-major (32-byte column
  segments).

A block's scale is E8M0 RCEIL: the smallest ``2^(e - 127) >= amax *
float32(1 / 448)``, read off the product's bits (``e`` is 255 for a NaN or
Inf ``amax``). Its elements are ``x * 2^(127 - e)``, exact, cast to
float8_e4m3fn rounding to nearest even and saturating (NaN, 0x7F, throughout
a block with ``e = 255``).

An ``x`` TMA can't read (a column stride other than 1, rows or base not
16-byte aligned) is copied contiguous first, as native copies it. The programs
cover ``x`` padded to the swizzled scales' 128-row and 128-column tiles, so a padding block reads zeros and writes the scale 0 that native's
swizzle pads with; the cast elements are stored for the ``M_pad = ceil(M / 32)
* 32`` rows native returns. Scale ``(r, c)`` of an ``[R, C]`` scale matrix
lands at byte ``(r // 128 * C_pad / 4 + c // 4) * 512 + r % 32 * 16 + r % 128
// 32 * 4 + c % 4`` of the swizzled ``[R_pad, C_pad]`` tensor.
"""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from torchtitan_kernels.kernels.launch import cdiv, TritonLauncher

# Every launch: no FMA contraction and no flush of subnormals (a bf16
# subnormal times 2^(127 - e) is exact and must stay so).
_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}

_BLOCK = 32


@triton.jit
def _e8m0_rceil(amax):
    """``(e, scale)``: the E8M0 RCEIL byte of ``amax`` (fp32, >= 0, NaN for a
    block holding NaN) as int32, and the fp32 ``2^(127 - e)`` the elements are
    multiplied by (NaN for ``e = 255``)."""
    y = amax * (1.0 / 448.0)
    bits = y.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    # A normal value rounds up when any mantissa bit is set; for a subnormal,
    # E8M0 byte 0 is 2^-127, so only values above it round up to 1.
    round_up = tl.where(exponent == 0, mantissa > 0x400000, mantissa != 0)
    e = tl.where(exponent == 0xFF, 0xFF, exponent + round_up.to(tl.int32))
    # 2^(127 - e) for e <= 253 (a bf16 amax keeps e <= 247).
    scale = ((254 - e) << 23).to(tl.float32, bitcast=True)
    scale = tl.where(e == 0xFF, float("nan"), scale)
    return e, scale


@triton.jit
def _amax(a, axis: tl.constexpr):
    # NaN (and Inf) as Inf: tl.max drops NaN, and either makes e = 255.
    return tl.max(tl.where(a == a, a, float("inf")), axis=axis)


@triton.jit
def _swizzled(r, c, C_PAD):
    """Byte offset of scale ``(r, c)`` in the swizzled layout."""
    tile = (r // 128) * (C_PAD // 4) + c // 4
    return tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4


@TritonLauncher
@triton.jit
def _cast_kernel(
    X,
    Q_ROW,
    Q_COL,
    S_ROW,
    S_COL,
    M_PAD,
    K,
    ROWWISE: tl.constexpr,
    COLWISE: tl.constexpr,
    ROW_C_PAD: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    m0 = pid_m * BM
    k0 = pid_k * BK
    # A TMA load: zeros past x's rows and columns.
    x = X.load([m0, k0]).to(tl.float32)
    a = tl.abs(x)
    rows = m0 + tl.arange(0, BM)
    cols = k0 + tl.arange(0, BK)
    if ROWWISE:
        NB: tl.constexpr = BK // 32
        e, scale = _e8m0_rceil(_amax(tl.reshape(a, (BM, NB, 32)), 2))
        q = tl.reshape(tl.reshape(x, (BM, NB, 32)) * scale[:, :, None], (BM, BK))
        Q_ROW.store([m0, k0], q.to(tl.float8e4nv))  # clipped to [M_pad, K]
        blocks = pid_k * NB + tl.arange(0, NB)
        tl.store(
            S_ROW + _swizzled(rows[:, None].to(tl.int64), blocks[None, :], ROW_C_PAD),
            e.to(tl.uint8),
        )
    if COLWISE:
        MB: tl.constexpr = BM // 32
        e, scale = _e8m0_rceil(_amax(tl.reshape(a, (MB, 32, BK)), 1))
        q = tl.reshape(tl.reshape(x, (MB, 32, BK)) * scale[:, None, :], (BM, BK))
        # Column-major: element (r, k) at k * M_pad + r.
        tl.store(
            Q_COL + cols[None, :].to(tl.int64) * M_PAD + rows[:, None],
            q.to(tl.float8e4nv),
            mask=(rows < M_PAD)[:, None] & (cols < K)[None, :],
        )
        # Column k's row block i: scale (k, i) of [K, M_pad / 32].
        col_c_pad = tl.cdiv(M_PAD, 128) * 4
        blocks = pid_m * MB + tl.arange(0, MB)
        tl.store(
            S_COL + _swizzled(cols[None, :].to(tl.int64), blocks[:, None], col_c_pad),
            e.to(tl.uint8),
        )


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
    m_pad = cdiv(m, _BLOCK) * _BLOCK
    r_pad = cdiv(m_pad, 128) * 128
    k_pad = cdiv(k, 128) * 128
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


def _launch_shape(rowwise: bool, colwise: bool) -> tuple[int, int, int]:
    """``(BM, BK, num_warps)``. Launch shape only: tuned on GB300, where the
    colwise stores (32-byte column segments) run fastest with one warp."""
    if colwise and rowwise:
        return 32, 64, 1
    if colwise:
        return 32, 128, 1
    return 32, 128, 2


def _tma_ready(x_MK: torch.Tensor) -> bool:
    """Whether a TMA descriptor can read ``x``: unit column stride, 16-byte
    aligned rows and base."""
    return (
        x_MK.stride(1) == 1
        and x_MK.stride(0) * x_MK.element_size() % 16 == 0
        and x_MK.data_ptr() % 16 == 0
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
    m_pad = cdiv(m, _BLOCK) * _BLOCK
    r_pad = cdiv(m_pad, 128) * 128
    k_pad = cdiv(k, 128) * 128
    outputs = cast_outputs(x_MK, rowwise, colwise)
    q_row, q_col, s_row, s_col = outputs
    bm, bk, num_warps = _launch_shape(rowwise, colwise)
    x_desc = TensorDescriptor(x_MK, [m, k], [x_MK.stride(0), 1], [bm, bk])
    # An orientation not requested passes stand-ins for its (unwritten)
    # outputs: an empty tensor's pointer can be null, which a launch rejects.
    if rowwise:
        q_row_desc = TensorDescriptor(q_row, [m_pad, k], [k, 1], [bm, bk])
        s_row_ptr = s_row.view(torch.uint8)
    else:
        q_row_desc, s_row_ptr = x_desc, x_MK
    q_col_ptr, s_col_ptr = (q_col, s_col.view(torch.uint8)) if colwise else (x_MK, x_MK)
    grid = (r_pad // bm, k_pad // bk)
    _cast_kernel[grid](
        x_desc,
        q_row_desc,
        q_col_ptr,
        s_row_ptr,
        s_col_ptr,
        m_pad,
        k,
        ROWWISE=rowwise,
        COLWISE=colwise,
        ROW_C_PAD=k_pad // _BLOCK,
        BM=bm,
        BK=bk,
        num_warps=num_warps,
        **_OPTIONS,
    )
    return outputs
