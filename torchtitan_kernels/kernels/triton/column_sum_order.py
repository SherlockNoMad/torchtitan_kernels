# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The summation order of ATen's CUDA sum over dim 0 of a contiguous
``[T, C]`` (``Reduce.cuh``, fp32 accumulators, C >= 2), as host helpers and
Triton pieces, for kernels that must be bitwise with an op whose native runs
it: a parameter gradient's ``sum_to_size`` over tokens, for example. (With
C = 1 ATen sums a contiguous vector, in another order.)

ATen's configuration (``setReduceConfig``) depends on T, C and the SM count,
never on the values (``column_sum_config``):

- Each thread takes ``output_vec_size`` adjacent columns (4, 2 or 1, as C
  allows), and a CTA is ``width x height`` threads, at most
  ``512 / output_vec_size``.
- If T >= min(16 * height, 256), the ``height`` warps split the rows;
  otherwise each thread sums its columns alone.
- If each thread then still has 256 rows or more and the grid is small,
  ``ctas`` CTAs split the rows too.

Thread (warp y, CTA z) sums rows ``y + height * z + (4 j + i) * stride``,
for ``j = 0, 1, ...``, into accumulator i (from +0). Then:

- it adds its accumulators as ``((a0 + a1) + a2) + a3``, and the warps
  combine by a halving tree (``warp_tree``, ``store_partials``);
- with several CTAs, the last one adds their sums: warp y adds CTAs
  y, y + height, ... in order, then the same tree (``combine_partials``);
- a ``[T, C]`` whose byte offsets don't fit in 32 bits is split into halves
  of rows, recursively (``row_pieces``), and each piece's sum is added into
  the output in order.

Using it, per row piece:

- ``partials(...)`` allocates each sum's CTA results, a strided ``[sums, C,
  height, slots]`` fp32: CTA z's goes to warp ``z % height``'s slot
  ``z // height``. Its memory layout depends on C. For a narrow C, each of
  the last step's chains is contiguous (slots padded to 16). For a wide C,
  the columns are, and CTA z writes row z as ATen does, so each CTA's
  store is coalesced instead of a scatter of 4-byte stores. The kernels
  take its ``.stride()``; Triton specializes a stride of 1, so the compiler
  sees which dimension is contiguous.
- The op's own kernel produces the values (products it recomputes or reads,
  or a fused pass that also writes other outputs), visits each
  ``(column block, CTA z)``'s rows in the order above with a
  ``[height, CB]`` block per step, and calls ``store_partials`` per sum.
- ``combine(...)`` runs ``column_sum_final_kernel``, which adds the CTAs
  (``combine_partials``) into ``out[sums, C]``, and onto it for a later
  piece. A kernel that applies a tail to the sums can call
  ``combine_partials`` itself.

An accumulator never holds -0, so a single CTA's sum passes through
unchanged. Measured on GB300 (sm_103, 152 SMs) with torch
2.17.0.dev20261215+cu132.
"""

import functools

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import cdiv, next_power_of_2, TritonLauncher

_MAX_THREADS = 512  # ATen's reduction block size limit
# The last step's chains are dependent adds; each thread keeps this many
# 4-CTA loads in flight to hide the memory latency.
_FINAL_UNROLL = 16
# From this C on, the partials are column-contiguous (see above). Measured on
# the backwards of grouped_offset_rmsnorm, gdn_gate and attention_residual:
# chain-contiguous is faster below it (up to 1.4x at C = 128, up to 2% at
# 2048), the two tie at 4096, and column-contiguous is 4% faster at 7168.
_WIDE_C = 4096


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


# A backward calls it once per call (and row piece) with a few shapes; the
# bound only stops shapes that change every call from growing the cache.
@functools.lru_cache(maxsize=256)
def column_sum_config(t: int, c: int, device: torch.device) -> tuple[int, int, int]:
    """``(height, ctas, stride)`` of ATen's sum over dim 0 of a contiguous
    ``[t, c]``: the warps along T (1 if they don't split the rows), the CTAs
    along T, and the row stride of a thread's accumulators. Cached: about
    3 us per call otherwise (the device's properties)."""
    assert c >= 2, "ATen sums a [T, 1] as a contiguous vector, in another order"
    props = torch.cuda.get_device_properties(device)
    out_vec = 4 if c % 4 == 0 else 2 if c % 2 == 0 else 1
    max_threads = _MAX_THREADS // out_vec
    dim0 = c // out_vec
    d0p = _last_pow2(dim0) if dim0 < max_threads else max_threads
    d1p = _last_pow2(t) if t < max_threads else max_threads
    width = min(d0p, 32)
    height = min(d1p, max_threads // width)
    width = min(d0p, max_threads // height)
    step_output = width
    if t >= min(height * 16, 256):  # the warps split the rows
        warps, stride = height, height
    else:
        warps, stride = 1, 1
        step_output *= height
    ctas = 1
    grid = -(-dim0 // step_output)
    target = props.multi_processor_count * (
        props.max_threads_per_multi_processor // (width * height)
    )
    per_thread = -(-t // stride)
    if warps > 1 and per_thread >= 256 and grid <= target:
        ctas = min(max(-(-target // grid), -(-per_thread // 256)), -(-per_thread // 16))
        stride *= ctas
    return warps, ctas, stride


def row_pieces(t: int, c: int, *, element_size: int) -> list[tuple[int, int]]:
    """``(first row, rows)`` of each piece ATen splits a contiguous ``[t, c]``
    of ``element_size``-byte elements into so its byte offsets fit in 32
    bits, in the order their sums are added."""
    pieces = []

    def split(start: int, n: int) -> None:
        if n * c * element_size - (element_size - 1) <= 2**31 - 1:
            pieces.append((start, n))
        else:
            split(start, n // 2)
            split(start + n // 2, n - n // 2)

    split(0, t)
    return pieces


def partials(
    num_sums: int, c: int, height: int, ctas: int, device: torch.device
) -> torch.Tensor:
    """The CTAs' results of ``num_sums`` column sums, a strided ``[num_sums,
    c, height, slots]`` fp32 (``slots``: ``ceil(ctas / height)``, padded to
    16 when each chain is contiguous). Kernels take its ``.stride()``."""
    slots = cdiv(ctas, height)
    kw = dict(device=device, dtype=torch.float32)
    if c < _WIDE_C:  # each chain contiguous
        slots = cdiv(slots, 16) * 16
        return torch.empty(num_sums, c, height, slots, **kw)
    # Columns contiguous, CTA z = y + height * slot at row z.
    return torch.empty(num_sums, slots, height, c, **kw).permute(0, 3, 2, 1)


def combine(part: torch.Tensor, out: torch.Tensor, ctas: int, *, accumulate: bool):
    """The last step for each of ``part``'s sums into ``out`` (``[sums, C]``
    fp32), added onto it with ``accumulate`` (a later row piece). ``out`` may
    be lower precision with one row piece; the store rounds to nearest even,
    the same as ``.to()``."""
    num_sums, c, height, _ = part.shape
    # Narrow column blocks, one chain per thread: each chain over the CTAs is
    # long, so the program keeps many loads in flight.
    cb = min(next_power_of_2(c), max(1, 32 // height), 128)
    column_sum_final_kernel[(cdiv(c, cb), num_sums)](
        part,
        out,
        ctas,
        c,
        part.stride(),
        BH=height,
        CB=cb,
        UNROLL=_FINAL_UNROLL,
        ACCUMULATE=accumulate,
        num_warps=max(1, min(16, height * cb // 32)),
        enable_fp_fusion=False,
    )


@triton.jit
def warp_tree(w, BH: tl.constexpr, CB: tl.constexpr):
    """``[BH, CB]`` -> ``[CB]``: ATen's ``block_y_reduce``,
    ``w[y] += w[y + o]`` for ``o = BH / 2, .., 1`` (BH <= 512)."""
    if BH >= 512:
        w = tl.sum(tl.reshape(w, [2, 256, CB]), axis=0)
    if BH >= 256:
        w = tl.sum(tl.reshape(w, [2, 128, CB]), axis=0)
    if BH >= 128:
        w = tl.sum(tl.reshape(w, [2, 64, CB]), axis=0)
    if BH >= 64:
        w = tl.sum(tl.reshape(w, [2, 32, CB]), axis=0)
    if BH >= 32:
        w = tl.sum(tl.reshape(w, [2, 16, CB]), axis=0)
    if BH >= 16:
        w = tl.sum(tl.reshape(w, [2, 8, CB]), axis=0)
    if BH >= 8:
        w = tl.sum(tl.reshape(w, [2, 4, CB]), axis=0)
    if BH >= 4:
        w = tl.sum(tl.reshape(w, [2, 2, CB]), axis=0)
    if BH >= 2:
        w = tl.sum(tl.reshape(w, [2, 1, CB]), axis=0)
    return tl.reshape(w, [CB])


@triton.jit
def store_partials(
    PART,
    a0,
    a1,
    a2,
    a3,
    z,
    cols,
    cmask,
    strides,
    BH: tl.constexpr,
    CB: tl.constexpr,
):
    """CTA z's result of one sum (``PART`` points at that sum in a
    ``partials``, whose ``.stride()`` is ``strides``): ``((a0 + a1) + a2) +
    a3`` per warp (``[BH, CB]`` each), then ``warp_tree``, at warp ``z %
    BH``'s slot ``z // BH``."""
    slot = cols * strides[1] + (z % BH) * strides[2] + (z // BH) * strides[3]
    tl.store(PART + slot, warp_tree(((a0 + a1) + a2) + a3, BH, CB), mask=cmask)


@triton.jit
def combine_partials(
    PART,
    ctas,
    cols,
    cmask,
    strides,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """One sum's total for ``cols`` from its CTAs' results (``PART`` points at
    that sum in a ``partials``, whose ``.stride()`` is ``strides``), as
    ATen's last CTA adds them: warp y adds CTAs y, y + BH, .. in order (4 per
    load), then ``warp_tree``. One CTA's result is final."""
    if ctas == 1:
        s = tl.load(PART + cols * strides[1], mask=cmask, other=0.0)
    else:
        y = tl.arange(0, BH)
        chain = tl.reshape(
            cols[None, :] * strides[1] + y[:, None] * strides[2], [BH * CB]
        )
        first = tl.reshape(tl.broadcast_to(y[:, None], [BH, CB]), [BH * CB])
        valid = tl.reshape(tl.broadcast_to(cmask[None, :], [BH, CB]), [BH * CB])
        acc = tl.zeros([BH * CB], tl.float32)
        m4 = tl.arange(0, 4)
        for kk in range(0, tl.cdiv(tl.cdiv(ctas, BH), 4 * UNROLL)):
            for u in tl.static_range(UNROLL):
                m = (kk * UNROLL + u) * 4 + m4
                mask = valid[:, None] & (first[:, None] + m[None, :] * BH < ctas)
                x = tl.load(
                    PART + chain[:, None] + m[None, :] * strides[3],
                    mask=mask,
                    other=0.0,
                )
                even, odd = tl.split(tl.reshape(x, [BH * CB, 2, 2]))
                x0, x2 = tl.split(even)
                x1, x3 = tl.split(odd)
                acc = (((acc + x0) + x1) + x2) + x3
        s = warp_tree(tl.reshape(acc, [BH, CB]), BH, CB)
    return s


@TritonLauncher
@triton.jit
def column_sum_final_kernel(
    PART,
    OUT,
    ctas,
    C,
    strides,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    """``OUT[s, cols]`` (``[sums, C]`` fp32) = ``combine_partials`` of sum s,
    plus ``OUT``'s value with ``ACCUMULATE``. Grid ``(cdiv(C, CB), sums)``."""
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < C
    PART += tl.program_id(1).to(tl.int64) * strides[0]
    OUT += tl.program_id(1) * C
    s = combine_partials(PART, ctas, cols, cmask, strides, BH, CB, UNROLL)
    if ACCUMULATE:
        s = tl.load(OUT + cols, mask=cmask, other=0.0) + s
    tl.store(OUT + cols, s, mask=cmask)
