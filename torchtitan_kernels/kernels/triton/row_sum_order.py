# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The summation order of ATen's CUDA reduction over the last dim of a
contiguous ``[rows, D]`` with fp32 accumulators (``Reduce.cuh``'s generic
reduction: ``sum``, ``mean``), as host helpers and Triton pieces, for kernels
that must be bitwise with an op whose native runs it: an RMSNorm's mean
square over D, the sum over D in its backward, or autograd's sum of a
broadcast product, for example.

ATen's configuration (``setReduceConfig``) depends on the number of rows, D
and the element size, never on the values. ``config`` models it for fp32
rows (at least ``MIN_ROWS`` of them, D a multiple of 4 from 128 to 16384)
and for 16-bit rows (bf16/fp16 values summed in fp32: any number of rows, D a
multiple of 8 from 128 to 65536):

- A row is read as 16-byte vectors of ``vec`` values (4 fp32, 8 16-bit).
  ATen's block is ``width x height`` threads, 512 at most: ``width`` threads
  along a row, ``min(32, D / vec)`` rounded down to a power of 2, and
  ``height = min(rows, 512 / width)`` rounded down to a power of 2; with few
  rows the row then widens to fill the block, ``width = min(D / vec,
  512 / height)``, again a power of 2 (up to 512 threads at one row).
- If each of the ``width`` threads would add ``min(16 height, 256)`` values
  or more, the block's ``height`` warps split one row (``warps``); else each
  warp takes its own row. A row has ``lanes = width * warps`` threads: thread
  ``x + width * y`` (``x`` along the row, ``y`` the warp).
- Lane ``l`` reads vectors ``l, l + lanes, l + 2 lanes, ...`` and adds
  element ``e`` of each into its accumulator ``e`` (from +0), in that order.
- It adds its accumulators in order, ``((a0 + a1) + a2) + ...``
  (``lane_chain``).
- The ``width`` threads of a row combine by a halving tree (``s[x] +
  s[x + width / 2]``, down to 1; across warps first when ``width`` is more
  than 32, as ATen's shared-memory stage runs before its warp shuffles), then
  the ``warps`` sums by another halving tree (``lane_tree``).

For fp32 that is one warp of 32 lanes per row, or 16 warps (512 lanes) once
each of 32 lanes would hold 256 values or more (``ceil(D / 32) >= 256``).

A kernel reproduces it by visiting the row in chunks of ``vec * lanes``
columns: for ``c0 = 0, vec * lanes, ...`` it loads ``[ROWS, vec * lanes]``
values at columns ``c0 + arange(vec * lanes)`` (masked to 0 past D) and adds
them elementwise into an fp32 ``[ROWS, vec * lanes]`` accumulator that starts
at +0; ``lane_tree(lane_chain(acc), warps)`` then gives each row's sum.
Neither the rows per program nor the kernel's warps change the result.

Fewer fp32 rows, and rows longer than ``config``'s range (where ATen also
splits a row across CTAs), aren't modeled; a kernel's ``covers()`` rejects them.
``tree`` is one halving tree over a row of threads, for kernels that model
those layouts themselves.
A ``mean`` multiplies the sum by ``mean_factor(rows, D)``, ``fp32(rows) /
fp32(rows * D)``: fp32(1 / D) unless ``rows * D`` is inexact in fp32.

Measured on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton
3.9.0; other torch builds or GPUs can change it.
"""

import struct
from typing import NamedTuple

import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import halving_tree, split8

# ATen's order is fixed from this many fp32 rows (outputs) up; fewer fp32
# rows aren't modeled.
MIN_ROWS = 16
# Shorter rows are summed in another order (seen at fp32 64); longer ones
# aren't measured.
_MIN_ROW_LEN = 128
_MAX_ROW_LEN = {4: 16384, 2: 65536}  # by element size
_MAX_THREADS = 512  # ATen's reduction block, at most
_WARP = 32
# setReduceConfig's thresholds for splitting a row across a block's warps.
_MIN_VALUES_PER_THREAD = 16
_MAX_VALUES_PER_THREAD = 256


class RowSumConfig(NamedTuple):
    lanes: int  # threads per row
    vec: int  # values per 16-byte vector, one accumulator each
    warps: int = 1  # warps that split the row; lanes / warps threads each


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def config(rows: int, row_len: int, element_size: int) -> RowSumConfig | None:
    """ATen's layout for summing ``rows`` contiguous rows of ``row_len``
    values of ``element_size`` bytes each (4: fp32; 2: bf16 or fp16) in
    fp32, or None where this module doesn't model it."""
    if element_size not in _MAX_ROW_LEN or rows < 1:
        return None
    vec = 16 // element_size
    if row_len % vec != 0 or not _MIN_ROW_LEN <= row_len <= _MAX_ROW_LEN[element_size]:
        return None
    if element_size == 4 and rows < MIN_ROWS:
        return None
    # setReduceConfig's set_block_dimension, over vectors along the row.
    dim0 = row_len // vec
    d0 = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1 = _last_pow2(rows) if rows < _MAX_THREADS else _MAX_THREADS
    width = min(d0, _WARP)
    height = min(d1, _MAX_THREADS // width)
    width = min(d0, _MAX_THREADS // height)
    per_thread = -(-row_len // width)
    split = per_thread >= min(height * _MIN_VALUES_PER_THREAD, _MAX_VALUES_PER_THREAD)
    warps = height if split else 1
    return RowSumConfig(lanes=width * warps, vec=vec, warps=warps)


def _fp32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def mean_factor(rows: int, row_len: int) -> float:
    """ATen's mean factor, ``fp32(rows) / fp32(rows * row_len)``, as an fp32
    value (two fp32 operands divided in double round once to fp32)."""
    return _fp32(_fp32(rows) / _fp32(rows * row_len))


@triton.jit
def lane_chain(acc, ROWS: tl.constexpr, LANES: tl.constexpr, VEC: tl.constexpr):
    """``[ROWS, VEC * LANES]`` accumulators -> ``[ROWS, LANES]``: each lane's
    ``VEC`` (adjacent columns) added in order, ``((a0 + a1) + a2) + ...``."""
    tl.static_assert(VEC == 4 or VEC == 8, "4 (fp32) or 8 (16-bit) per vector")
    if VEC == 8:
        a0, a1, a2, a3, a4, a5, a6, a7 = split8(
            tl.reshape(acc, [ROWS, LANES, 8]), ROWS, LANES
        )
        s = ((((((a0 + a1) + a2) + a3) + a4) + a5) + a6) + a7
    else:
        a = tl.reshape(acc, [ROWS, LANES, 2, 2])
        a_even, a_odd = tl.split(a)  # columns 4 l + {0, 2} and 4 l + {1, 3}
        a0, a2 = tl.split(a_even)
        a1, a3 = tl.split(a_odd)
        s = ((a0 + a1) + a2) + a3
    return s


@triton.jit
def lane_tree(s, ROWS: tl.constexpr, LANES: tl.constexpr, WARPS: tl.constexpr = 0):
    """``[ROWS, LANES]`` lane sums -> ``[ROWS]``: a halving tree over each
    warp's ``LANES / WARPS`` threads (lanes ``x + (LANES / WARPS) * y``), then
    one over the ``WARPS`` warps' sums. ``WARPS`` is ``config``'s ``warps``;
    left out, it's ``LANES / 32`` past 32 lanes (fp32's 16 warps of 32), else
    1."""
    W: tl.constexpr = WARPS if WARPS > 0 else (LANES // 32 if LANES > 32 else 1)
    s = halving_tree(s, ROWS, W, LANES // W)
    if W > 1:
        s = halving_tree(s, ROWS, 1, W)
    return tl.reshape(s, [ROWS])


@triton.jit
def tree(s, ROWS: tl.constexpr, N: tl.constexpr):
    """``[ROWS, N]`` -> ``[ROWS]``: one halving tree over N lanes (a power of
    2 up to 512), lane i taking lane i + N / 2 first, down to 1: ATen's
    ``block_x_reduce`` over one row of threads, and ``lane_tree`` with one
    warp. Written as ``[ROWS, 2, N / 2]`` steps; some kernels compile to
    other code with ``lane_tree``'s."""
    if N >= 512:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 256]), axis=1), [ROWS, 256])
    if N >= 256:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 128]), axis=1), [ROWS, 128])
    if N >= 128:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 64]), axis=1), [ROWS, 64])
    if N >= 64:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 32]), axis=1), [ROWS, 32])
    if N >= 32:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 16]), axis=1), [ROWS, 16])
    if N >= 16:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 8]), axis=1), [ROWS, 8])
    if N >= 8:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 4]), axis=1), [ROWS, 4])
    if N >= 4:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 2]), axis=1), [ROWS, 2])
    if N >= 2:
        s = tl.reshape(tl.sum(tl.reshape(s, [ROWS, 2, 1]), axis=1), [ROWS, 1])
    return tl.reshape(s, [ROWS])
