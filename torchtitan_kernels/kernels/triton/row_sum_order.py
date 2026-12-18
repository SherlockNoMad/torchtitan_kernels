# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The summation order of ATen's CUDA reduction over the last dim of a
contiguous fp32 ``[rows, D]`` (``Reduce.cuh``'s generic reduction: ``sum``,
``mean``, fp32 accumulators), as host helpers and Triton pieces, for kernels
that must be bitwise with an op whose native runs it: an RMSNorm's mean
square over D, or the sum over D in its backward, for example.

ATen's configuration (``setReduceConfig``) depends on the number of rows, D
and the element size, never on the values. Where ``config`` models it (at
least ``MIN_ROWS`` rows, fp32, D a multiple of 4 in its range):

- A row is read as 16-byte vectors of ``vec`` = 4 values by ``lanes``
  threads: one warp (32 lanes), or 16 warps (512 lanes) once each of 32
  lanes would hold 256 values or more (``ceil(D / 32) >= 256``).
- Lane ``l`` reads vectors ``l, l + lanes, l + 2 lanes, ...`` and adds
  element ``e`` of each into its accumulator ``e`` (from +0), in that order.
- It adds its accumulators as ``((a0 + a1) + a2) + a3`` (``lane_chain``).
- The lanes combine by a halving tree within each warp (``s[x] + s[x + 16]``,
  then 8, .., 1), then the warps' sums by another halving tree
  (``lane_tree``).

A kernel reproduces it by visiting the row in chunks of ``vec * lanes``
columns: for ``c0 = 0, vec * lanes, ...`` it loads ``[ROWS, vec * lanes]``
values at columns ``c0 + arange(vec * lanes)`` (masked to 0 past D) and adds
them elementwise into an fp32 ``[ROWS, vec * lanes]`` accumulator that starts
at +0; ``lane_tree(lane_chain(acc))`` then gives each row's sum. Neither the
rows per program nor the warps change the result.

With fewer rows ATen gives a row more lanes, another order; a kernel leaves
those to native. A ``mean`` multiplies the sum by ``mean_factor(rows, D)``,
``fp32(rows) / fp32(rows * D)``: fp32(1 / D) unless ``rows * D`` is inexact
in fp32.

Measured on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton
3.9.0; other torch builds or GPUs can change it.
"""

import struct
from typing import NamedTuple

import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import row_sum

# ATen's order is fixed from this many rows (outputs) up.
MIN_ROWS = 16
# Shorter rows are summed in another order (seen at 64); longer ones aren't
# measured.
_MIN_ROW_LEN = 128
_MAX_ROW_LEN = 16384
# Past this many values per lane of a warp, a row's 16 warps share it.
_SPLIT_VALUES = 256


class RowSumConfig(NamedTuple):
    lanes: int  # threads per row
    vec: int  # values per 16-byte vector, one accumulator each


def config(rows: int, row_len: int, element_size: int) -> RowSumConfig | None:
    """ATen's layout for summing ``rows`` contiguous rows of ``row_len``
    values of ``element_size`` bytes each, or None where this module doesn't
    model it."""
    if (
        rows < MIN_ROWS
        or element_size != 4
        or row_len % 4 != 0
        or not _MIN_ROW_LEN <= row_len <= _MAX_ROW_LEN
    ):
        return None
    lanes = 512 if -(-row_len // 32) >= _SPLIT_VALUES else 32
    return RowSumConfig(lanes=lanes, vec=4)


def _fp32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def mean_factor(rows: int, row_len: int) -> float:
    """ATen's mean factor, ``fp32(rows) / fp32(rows * row_len)``, as an fp32
    value (two fp32 operands divided in double round once to fp32)."""
    return _fp32(_fp32(rows) / _fp32(rows * row_len))


@triton.jit
def lane_chain(acc, ROWS: tl.constexpr, LANES: tl.constexpr, VEC: tl.constexpr):
    """``[ROWS, VEC * LANES]`` accumulators -> ``[ROWS, LANES]``: each lane's
    ``VEC`` (adjacent columns) as ``((a0 + a1) + a2) + a3``."""
    tl.static_assert(VEC == 4, "fp32 rows: 4 values per vector")
    a = tl.reshape(acc, [ROWS, LANES, 2, 2])
    a_even, a_odd = tl.split(a)  # columns 4 l + {0, 2} and 4 l + {1, 3}
    a0, a2 = tl.split(a_even)
    a1, a3 = tl.split(a_odd)
    return ((a0 + a1) + a2) + a3


@triton.jit
def lane_tree(s, ROWS: tl.constexpr, LANES: tl.constexpr):
    """``[ROWS, LANES]`` lane sums -> ``[ROWS]``: the halving trees within
    each warp, then over the warps (the same trees as ``rmsnorm_order``'s
    ``row_sum``)."""
    return row_sum(s, ROWS, LANES)
