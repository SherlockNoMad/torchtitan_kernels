# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernel for ``gdn_split_in_proj``: copies, so bitwise with native.

Dims: T tokens, G key heads, six sections per key head of widths
``S = split_sizes`` (``[K, K, E, E, R, R]`` in every model: q, k, v, z, a,
b), P = sum(S) channels per key head, C = G * P. Row t of ``projected_TC``
is G groups of P channels; head g's sections go to

    q  -> mixed_qkv_TQ[t, g * S0 :]               (Q = G * (S0 + S1 + S2))
    k  -> mixed_qkv_TQ[t, G * S0 + g * S1 :]
    v  -> mixed_qkv_TQ[t, G * (S0 + S1) + g * S2 :]
    z  -> gate[t, g * S3 :]                       (gate_THV as [T, G * S3])
    a  -> a_TH[t, g * S4 :]
    b  -> b_TH[t, g * S5 :]

each a contiguous run of its width. One kernel copies every section, either
way: the forward from ``projected_TC`` to the four outputs, the backward from
the four output gradients into ``projected_TC``'s gradient (every element of
it is one element of one of them, so nothing is zero-filled or added).

A program copies BLOCK_T rows of one key head: each section as one tile of
the largest power of two of its width and one of the rest (384 = 256 + 128),
all six loaded before any is stored, so the program's loads are in flight
together. The dims and row strides are constexprs, so every offset's
alignment is known and Triton vectorizes each run as wide as it allows
(16-byte accesses to the outputs; to ``projected_TC`` as its per-head width
allows). Programs go key head fastest, so a row's heads run together.
Elements are copied as integers of their size: nothing converts the bits.

Offsets are int32 within a program, from its first row's int64 offset, so
any T runs (2^31 elements and more).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0.
"""

import torch
import triton
import triton.language as tl

# The dtypes the kernel copies, as the integer of their size.
_AS_INT = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
}

# Launch shape: BLOCK_T rows of one key head per program, the most (a power
# of two up to 32) within this many elements, and 4 warps: the best of a
# sweep of 2 to 16 rows and 4 or 8 warps over the models' dims at 4k and
# 16k tokens (within 2% of each other at 64k and 128k for the TP2 shards).
# The bits don't depend on it.
_PROGRAM_ELEMENTS = 8192
# Row strides (and channels) up to this keep a program's offsets (32 rows at
# most) within int32; larger row strides are copied to contiguous rows first.
_MAX_ROW_STRIDE = 2**31 // 32


@triton.jit
def _load(
    ptr,
    STRIDE: tl.constexpr,
    rows,
    row_mask,
    WIDTH: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Columns [START, START + BLOCK) of the program's rows, those below WIDTH.
    columns = START + tl.arange(0, BLOCK)
    if START + BLOCK <= WIDTH:
        mask = row_mask[:, None]
    else:
        mask = row_mask[:, None] & (columns < WIDTH)[None, :]
    return tl.load(ptr + rows[:, None] * STRIDE + columns[None, :], mask=mask)


@triton.jit
def _store(
    ptr,
    STRIDE: tl.constexpr,
    rows,
    row_mask,
    values,
    WIDTH: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    columns = START + tl.arange(0, BLOCK)
    if START + BLOCK <= WIDTH:
        mask = row_mask[:, None]
    else:
        mask = row_mask[:, None] & (columns < WIDTH)[None, :]
    tl.store(ptr + rows[:, None] * STRIDE + columns[None, :], values, mask=mask)


@triton.jit
def _get(
    x,
    X_STRIDE: tl.constexpr,
    y,
    Y_STRIDE: tl.constexpr,
    rows,
    row_mask,
    WIDTH: tl.constexpr,
    HI: tl.constexpr,
    LO: tl.constexpr,
    TO_X: tl.constexpr,
):
    # One section of the program's rows, from y with TO_X, else from x: as
    # columns [0, HI) and [HI, HI + LO) (none if LO is 0).
    if TO_X:
        src = y
        SRC_STRIDE: tl.constexpr = Y_STRIDE
    else:
        src = x
        SRC_STRIDE: tl.constexpr = X_STRIDE
    hi = _load(src, SRC_STRIDE, rows, row_mask, WIDTH, 0, HI)
    if LO > 0:
        lo = _load(src, SRC_STRIDE, rows, row_mask, WIDTH, HI, LO)
    else:
        lo = hi
    return hi, lo


@triton.jit
def _put(
    x,
    X_STRIDE: tl.constexpr,
    y,
    Y_STRIDE: tl.constexpr,
    rows,
    row_mask,
    tiles,
    WIDTH: tl.constexpr,
    HI: tl.constexpr,
    LO: tl.constexpr,
    TO_X: tl.constexpr,
):
    # The section _get loaded, to x with TO_X, else to y.
    if TO_X:
        dst = x
        DST_STRIDE: tl.constexpr = X_STRIDE
    else:
        dst = y
        DST_STRIDE: tl.constexpr = Y_STRIDE
    hi, lo = tiles
    _store(dst, DST_STRIDE, rows, row_mask, hi, WIDTH, 0, HI)
    if LO > 0:
        _store(dst, DST_STRIDE, rows, row_mask, lo, WIDTH, HI, LO)


@triton.jit
def _split_kernel(
    x_ptr,
    qkv_ptr,
    gate_ptr,
    a_ptr,
    b_ptr,
    num_tokens,
    X_STRIDE: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    A_STRIDE: tl.constexpr,
    B_STRIDE: tl.constexpr,
    G: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    HI0: tl.constexpr,
    HI1: tl.constexpr,
    HI2: tl.constexpr,
    HI3: tl.constexpr,
    HI4: tl.constexpr,
    HI5: tl.constexpr,
    LO0: tl.constexpr,
    LO1: tl.constexpr,
    LO2: tl.constexpr,
    LO3: tl.constexpr,
    LO4: tl.constexpr,
    LO5: tl.constexpr,
    BLOCK_T: tl.constexpr,
    TO_X: tl.constexpr,
):
    # Rows [first, first + BLOCK_T) of key head g: x -> the outputs, or the
    # outputs -> x with TO_X. Every load, then every store, so all of the
    # program's loads are in flight at once.
    P: tl.constexpr = S0 + S1 + S2 + S3 + S4 + S5
    pid = tl.program_id(0)
    g = pid % G
    first = (pid // G).to(tl.int64) * BLOCK_T
    rows = tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens - first
    x = x_ptr + first * X_STRIDE + g * P
    qkv = qkv_ptr + first * QKV_STRIDE
    q = qkv + g * S0
    k = qkv + G * S0 + g * S1
    v = qkv + G * (S0 + S1) + g * S2
    z = gate_ptr + first * GATE_STRIDE + g * S3
    a = a_ptr + first * A_STRIDE + g * S4
    b = b_ptr + first * B_STRIDE + g * S5
    x1 = x + S0
    x2 = x1 + S1
    x3 = x2 + S2
    x4 = x3 + S3
    x5 = x4 + S4
    t0 = _get(x, X_STRIDE, q, QKV_STRIDE, rows, row_mask, S0, HI0, LO0, TO_X)
    t1 = _get(x1, X_STRIDE, k, QKV_STRIDE, rows, row_mask, S1, HI1, LO1, TO_X)
    t2 = _get(x2, X_STRIDE, v, QKV_STRIDE, rows, row_mask, S2, HI2, LO2, TO_X)
    t3 = _get(x3, X_STRIDE, z, GATE_STRIDE, rows, row_mask, S3, HI3, LO3, TO_X)
    t4 = _get(x4, X_STRIDE, a, A_STRIDE, rows, row_mask, S4, HI4, LO4, TO_X)
    t5 = _get(x5, X_STRIDE, b, B_STRIDE, rows, row_mask, S5, HI5, LO5, TO_X)
    _put(x, X_STRIDE, q, QKV_STRIDE, rows, row_mask, t0, S0, HI0, LO0, TO_X)
    _put(x1, X_STRIDE, k, QKV_STRIDE, rows, row_mask, t1, S1, HI1, LO1, TO_X)
    _put(x2, X_STRIDE, v, QKV_STRIDE, rows, row_mask, t2, S2, HI2, LO2, TO_X)
    _put(x3, X_STRIDE, z, GATE_STRIDE, rows, row_mask, t3, S3, HI3, LO3, TO_X)
    _put(x4, X_STRIDE, a, A_STRIDE, rows, row_mask, t4, S4, HI4, LO4, TO_X)
    _put(x5, X_STRIDE, b, B_STRIDE, rows, row_mask, t5, S5, HI5, LO5, TO_X)


def covers(
    projected_TC: torch.Tensor, split_sizes: list[int], value_head_dim: int
) -> bool:
    """A 2-D CUDA tensor of bf16, fp16 or fp32, any strides; six positive
    ``split_sizes`` whose sum divides its channels (at most 2^26); a
    positive ``value_head_dim`` that divides the z channels of every key
    head."""
    if not (
        isinstance(projected_TC, torch.Tensor)
        and projected_TC.dim() == 2
        and projected_TC.is_cuda
        and projected_TC.dtype in _AS_INT
        and len(split_sizes) == 6
        and all(type(s) is int and s > 0 for s in split_sizes)
        and type(value_head_dim) is int
        and value_head_dim > 0
    ):
        return False
    num_channels = projected_TC.shape[1]
    per_head = sum(split_sizes)
    if not 0 < num_channels <= _MAX_ROW_STRIDE or num_channels % per_head:
        return False
    return (num_channels // per_head * split_sizes[3]) % value_head_dim == 0


def _tiles(width: int) -> tuple[int, int]:
    """``(HI, LO)``: a section of ``width`` columns as a tile of HI columns,
    the largest power of two up to ``width``, and one of LO, the next power
    of two of the rest (0: none). 384 = 256 + 128, so R = 3's value
    sections have no masked columns."""
    hi = 1 << (width.bit_length() - 1)
    return hi, (triton.next_power_of_2(width - hi) if width > hi else 0)


def _block_t(per_head: int) -> int:
    """Rows per program (see ``_PROGRAM_ELEMENTS``)."""
    return min(32, 1 << max(0, (_PROGRAM_ELEMENTS // per_head).bit_length() - 1))


def _rows(x: torch.Tensor, width: int) -> torch.Tensor:
    """``x`` as ``[T, width]`` rows the kernel reads in place (contiguous
    columns, a row stride up to ``_MAX_ROW_STRIDE``), else a contiguous
    copy."""
    if (x.stride(-1) == 1 or width <= 1) and x.stride(0) <= _MAX_ROW_STRIDE:
        try:
            return x.view(x.shape[0], width)
        except RuntimeError:
            pass
    return x.contiguous().view(x.shape[0], width)


def _row_stride(x: torch.Tensor) -> int:
    # A single row's stride is never used.
    return x.stride(0) if x.shape[0] > 1 else 0


def _launch(
    x: torch.Tensor,
    qkv: torch.Tensor,
    gate: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    split_sizes: list[int],
    to_x: bool,
) -> None:
    num_tokens = x.shape[0]
    per_head = sum(split_sizes)
    num_key_heads = x.shape[1] // per_head
    if num_tokens == 0:
        return
    as_int = _AS_INT[x.dtype]
    block_t = _block_t(per_head)
    tiles = [_tiles(s) for s in split_sizes]
    grid = (triton.cdiv(num_tokens, block_t) * num_key_heads,)
    _split_kernel[grid](
        x.view(as_int),
        qkv.view(as_int),
        gate.view(as_int),
        a.view(as_int),
        b.view(as_int),
        num_tokens,
        X_STRIDE=_row_stride(x),
        QKV_STRIDE=_row_stride(qkv),
        GATE_STRIDE=_row_stride(gate),
        A_STRIDE=_row_stride(a),
        B_STRIDE=_row_stride(b),
        G=num_key_heads,
        **{f"S{i}": s for i, s in enumerate(split_sizes)},
        **{f"HI{i}": hi for i, (hi, _) in enumerate(tiles)},
        **{f"LO{i}": lo for i, (_, lo) in enumerate(tiles)},
        BLOCK_T=block_t,
        TO_X=to_x,
        num_warps=4,
        enable_fp_fusion=False,
        enable_reflect_ftz=False,
    )


def split(
    projected_TC: torch.Tensor, split_sizes: list[int], value_head_dim: int
) -> list[torch.Tensor]:
    """``[mixed_qkv_TQ, a_TH, b_TH, gate_THV]``, contiguous, from
    ``projected_TC`` (read in place if its channels are contiguous)."""
    num_tokens, num_channels = projected_TC.shape
    num_key_heads = num_channels // sum(split_sizes)
    s0, s1, s2, s3, s4, s5 = split_sizes
    x = _rows(projected_TC, num_channels)
    new = projected_TC.new_empty
    qkv = new(num_tokens, num_key_heads * (s0 + s1 + s2))
    gate = new(num_tokens, num_key_heads * s3 // value_head_dim, value_head_dim)
    a = new(num_tokens, num_key_heads * s4)
    b = new(num_tokens, num_key_heads * s5)
    rows_z = gate.view(num_tokens, num_key_heads * s3)
    _launch(x, qkv, rows_z, a, b, split_sizes, to_x=False)
    return [qkv, a, b, gate]


def merge(
    grad_qkv: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    grad_gate: torch.Tensor,
    split_sizes: list[int],
) -> torch.Tensor:
    """``projected_TC``'s gradient, contiguous ``[T, C]``: each output
    gradient copied into its key heads' sections (read in place if each
    row's channels are contiguous)."""
    num_tokens = grad_qkv.shape[0]
    s0, s1, s2, s3, s4, s5 = split_sizes
    num_key_heads = grad_qkv.shape[1] // (s0 + s1 + s2)
    dtype = grad_qkv.dtype
    qkv, a, b = (
        _rows(t.to(dtype), num_key_heads * s)
        for t, s in ((grad_qkv, s0 + s1 + s2), (grad_a, s4), (grad_b, s5))
    )
    gate = _rows(grad_gate.to(dtype), num_key_heads * s3)
    grad = grad_qkv.new_empty(num_tokens, num_key_heads * sum(split_sizes))
    _launch(grad, qkv, gate, a, b, split_sizes, to_x=True)
    return grad
