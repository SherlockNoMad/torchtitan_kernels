# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The order of ATen's vectorized CUDA LayerNorm (``layer_norm_kernel.cu``):
its forward's per-row Welford mean and variance and its input gradient's two
row sums, as Triton pieces, for kernels that must be bitwise with an op whose
native runs ``torch.nn.functional.layer_norm``.

ATen runs these kernels for fp32, fp16 and bf16 rows of N values when N is a
multiple of 4 and its tensors are 8-byte aligned (a contiguous input, or the
contiguous copy ATen makes of a strided one) (``covers``); otherwise it runs
``RowwiseMomentsCUDAKernel``, another order. One CTA takes a row, and thread
``t = 32 w + l`` (warp w, lane l) reads its 4-value vectors ``t, t + 128,
...``: columns ``512 k + 4 t + e``. A kernel loads a row as ``ceil(N / 512)``
chunks ``[rows, 128, 4]`` at those columns (masked past N) and passes each
chunk to the per-thread steps in order; a thread past the row holds nothing
(forward) or +0 sums (input gradient). nvcc contracts a multiply into a
following add as below (read from the kernels' SASS).

Forward (``vectorized_layer_norm_kernel``, W = 4 warps, or 2 for N <= 256 and
1 for N <= 128):

- Each thread runs Welford's update over its values in order (k, then e),
  from ``(mean, m2) = (+0, +0)``: its n-th value x gives ``delta = x - mean``,
  ``mean = fma(delta, fl(1 / n), mean)``, ``m2 = fma(delta, x - mean, m2)``
  (``welford_chunk``), ``fl(1 / n)`` correctly rounded.
- Each warp combines its lanes by a halving tree (lane i with lane i + o, for
  o = 16, 8, .., 1), then the W warps by another, each step
  ``cuWelfordCombine(own, other)`` of counts ``c_own``, ``c_other``:
  ``c = c_other + c_own``, ``n_B = fl(c_own * fl(1 / c))``, ``delta =
  mean_own - mean_other``, ``mean = fma(delta, n_B, mean_other)`` (``mean_own``
  when ``c_other`` is 0), ``m2 = fma(n_B, c_other * (delta * delta), m2_other
  + m2_own)``; two empty sides give an empty one (``welford_row``).
- ``var = div.rn(m2, N)``, ``rstd = rsqrt(var + eps)`` (libdevice's, without
  flushing denormals, as ``rsqrtf``); the output is ``rstd * (x - mean)``,
  with a weight ``fma(weight, rstd * (x - mean), bias)`` (or ``weight *
  (rstd * (x - mean))``), rounded once.

Input gradient (``layer_norm_grad_input_kernel_vectorized``, up to 128
threads per row):

- Each thread visits the same values in the same order and adds, from +0,
  ``s1 = s1 + dy_w`` and ``s2 = fma(dy_w * (x - mean), rstd, s2)``, where
  ``dy_w`` is ``dy * weight``, or ``dy`` without a weight (``grad_chunk``).
- Each sum is ATen's ``BlockReduceSum``: a halving tree per warp, then warp 0
  adds the warp sums, its other lanes holding +0, by another halving tree
  (``block_sum``; ATen's fewer threads for N < 512 add only +0s less).
- ``dx = (fma(dy, fl(N * weight), -(s2 * ((x - mean) * rstd))) - s1) *
  (fl(1 / N) * rstd)``, N for ``fl(N * weight)`` without a weight
  (``input_grad``), rounded once.

The order depends on N only, never on the number of rows, and the launch
shape (rows and warps per program) doesn't change it. Checked bit for bit
against native on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0, with and without a weight, at 31 N from 4 to 8192 (multiples
of 512 and not, every warp count; ``layer_norm`` and ``flux_adaln_modulate``)
and 1 to 262144 rows. Other torch builds or GPUs can change the order.
"""

import triton
import triton.language as tl

from torchtitan_kernels.kernels.launch import next_power_of_2
from torchtitan_kernels.kernels.triton.rmsnorm_order import halving_tree, split4

_WARP = tl.constexpr(32)
CHUNK = tl.constexpr(512)  # a row's columns per chunk: a vector per thread


def covers(row_len: int) -> bool:
    """Whether ATen runs the vectorized kernels (given aligned tensors) on
    rows of ``row_len`` values."""
    return row_len > 0 and row_len % 4 == 0


def threads(row_len: int) -> int:
    """ATen's threads per row of ``row_len`` values, which the pieces below
    take as ``[R, threads, ...]`` tensors: the forward's (4 warps, or 2 or 1
    for short rows). The input gradient's are the row's vectors rounded up
    to a warp, at most 128: the same, but 3 warps for 257 to 384 values,
    whose sums are those of 4 warps with +0 in the last."""
    return 128 if row_len > 256 else 64 if row_len > 128 else 32


def last_threads(row_len: int) -> int:
    """The threads, a power of 2, that can hold some of a row's partial last
    chunk (``welford_last_chunk``), 0 if the row has none."""
    left = row_len % CHUNK.value
    return next_power_of_2(left // 4) if left else 0


@triton.jit
def welford_chunk(x, mean, m2, R: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    """Each thread's Welford update over chunk ``K`` of its row of ``N``
    values: ``x`` is ``[R, T, 4]`` fp32, ``mean`` and ``m2`` ``[R, T]``, for
    threads ``[0, T)`` (all, or the first ones); its values are the thread's
    ``4 K + 1`` .. ``4 K + 4``-th, if it has the chunk (``512 K + 4 t <
    N``)."""
    T: tl.constexpr = x.shape[1]
    x0, x1, x2, x3 = split4(x, R, T)
    m0 = mean
    s0 = m2
    delta = x0 - mean
    mean = tl.fma(delta, 1.0 / (4 * K + 1), mean)
    m2 = tl.fma(delta, x0 - mean, m2)
    delta = x1 - mean
    mean = tl.fma(delta, 1.0 / (4 * K + 2), mean)
    m2 = tl.fma(delta, x1 - mean, m2)
    delta = x2 - mean
    mean = tl.fma(delta, 1.0 / (4 * K + 3), mean)
    m2 = tl.fma(delta, x2 - mean, m2)
    delta = x3 - mean
    mean = tl.fma(delta, 1.0 / (4 * K + 4), mean)
    m2 = tl.fma(delta, x3 - mean, m2)
    if K * CHUNK + 4 * T > N:  # some threads are past the row: they keep theirs
        has = (K * CHUNK + 4 * tl.arange(0, T) < N)[None, :]
        mean = tl.where(has, mean, m0)
        m2 = tl.where(has, m2, s0)
    return mean, m2


@triton.jit
def _first_lanes(v, R: tl.constexpr, TL: tl.constexpr):
    # [R, T] -> its lanes [0, TL), [R, TL] (a sum with -0.0, which is exact).
    T: tl.constexpr = v.shape[1]
    v = tl.reshape(v, [R, T // TL, TL])
    first = tl.arange(0, T // TL)[None, :, None] == 0
    return tl.sum(tl.where(first, v, -0.0), axis=1)


@triton.jit
def _set_first_lanes(v, lo, R: tl.constexpr):
    # [R, T] with its lanes [0, TL) replaced by lo ([R, TL]).
    T: tl.constexpr = v.shape[1]
    TL: tl.constexpr = lo.shape[1]
    v = tl.reshape(v, [R, T // TL, TL])
    first = tl.arange(0, T // TL)[None, :, None] == 0
    return tl.reshape(tl.where(first, lo[:, None, :], v), [R, T])


@triton.jit
def welford_last_chunk(x, mean, m2, R: tl.constexpr, N: tl.constexpr):
    """``welford_chunk`` over the row's partial last chunk (N not a multiple
    of 512), given on the threads that can have it: ``x`` is ``[R, TL, 4]``
    for threads ``[0, TL)``, ``mean`` and ``m2`` ``[R, T]``."""
    TL: tl.constexpr = x.shape[1]
    mean_lo = _first_lanes(mean, R, TL)
    m2_lo = _first_lanes(m2, R, TL)
    mean_lo, m2_lo = welford_chunk(x, mean_lo, m2_lo, R, N // CHUNK, N)
    return _set_first_lanes(mean, mean_lo, R), _set_first_lanes(m2, m2_lo, R)


@triton.jit
def _halves(v, R: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    # [R, G * N] -> lanes [0, N / 2) and [N / 2, N) of each group of N, each
    # selected by a sum with -0.0, which is exact.
    v = tl.reshape(v, [R, G, 2, N // 2])
    half = tl.arange(0, 2)[None, None, :, None]
    lo = tl.sum(tl.where(half == 0, v, -0.0), axis=2)
    hi = tl.sum(tl.where(half == 1, v, -0.0), axis=2)
    return tl.reshape(lo, [R, G * (N // 2)]), tl.reshape(hi, [R, G * (N // 2)])


@triton.jit
def _combine(mean, m2, R: tl.constexpr, G: tl.constexpr, N: tl.constexpr, C):
    # cuWelfordCombine(own, other) of lanes i and i + N / 2 in each group of N,
    # both holding C values.
    mean_own, mean_other = _halves(mean, R, G, N)
    m2_own, m2_other = _halves(m2, R, G, N)
    c = tl.full([], C, tl.float32)
    n_b = c * tl.full([], 1.0 / (2 * C), tl.float32)
    delta = mean_own - mean_other
    mean = tl.fma(delta, n_b, mean_other)
    m2 = tl.fma(n_b, c * (delta * delta), m2_other + m2_own)
    return mean, m2


@triton.jit
def _combine_by_warp(
    mean,
    m2,
    R: tl.constexpr,
    N: tl.constexpr,
    W_FULL: tl.constexpr,
    C_FULL: tl.constexpr,
    C_PART: tl.constexpr,
):
    # _combine in each of 4 warps (groups of N lanes), whose lanes hold
    # C_FULL values each in the first W_FULL warps, else C_PART.
    mean_own, mean_other = _halves(mean, R, 4, N)
    m2_own, m2_other = _halves(m2, R, 4, N)
    full = (tl.arange(0, 4 * (N // 2)) < W_FULL * (N // 2))[None, :]
    c = tl.where(full, C_FULL * 1.0, C_PART * 1.0)
    n_b = c * tl.where(full, 1.0 / (2 * C_FULL), 1.0 / (2 * C_PART))
    delta = mean_own - mean_other
    mean = tl.fma(delta, n_b, mean_other)
    m2 = tl.fma(n_b, c * (delta * delta), m2_other + m2_own)
    return mean, m2


@triton.jit
def _combine_empty(mean, m2, R: tl.constexpr, G: tl.constexpr, N: tl.constexpr, C):
    # cuWelfordCombine(own, other) of lanes i and i + N / 2 in each group of
    # N, own holding C values and other none (or both none, all +0).
    mean_own, mean_other = _halves(mean, R, G, N)
    m2_own, m2_other = _halves(m2, R, G, N)
    n_b = tl.full([], C, tl.float32) * tl.full([], 1.0 / C, tl.float32)
    delta = mean_own - mean_other
    m2 = tl.fma(n_b, 0.0 * (delta * delta), m2_other + m2_own)
    return mean_own, m2


@triton.jit
def _combine_warps(mean, m2, R: tl.constexpr, C0, C1, C2, C3):
    # cuWelfordCombine's tree over 4 warps ([R, 4]) holding C0 .. C3 values
    # (none empty): warps 0 and 1 with 2 and 3, then 0 with 1.
    mean_own, mean_other = _halves(mean, R, 1, 4)
    m2_own, m2_other = _halves(m2, R, 1, 4)
    first = tl.arange(0, 2)[None, :] == 0
    c_other = tl.where(first, C2 * 1.0, C3 * 1.0)
    n_b = tl.where(first, C0 * 1.0, C1 * 1.0) * tl.where(
        first, 1.0 / (C0 + C2), 1.0 / (C1 + C3)
    )
    delta = mean_own - mean_other
    mean = tl.fma(delta, n_b, mean_other)
    m2 = tl.fma(n_b, c_other * (delta * delta), m2_other + m2_own)
    mean_own, mean_other = _halves(mean, R, 1, 2)
    m2_own, m2_other = _halves(m2, R, 1, 2)
    n_b = tl.full([], C0 + C2, tl.float32) * tl.full(
        [], 1.0 / (C0 + C1 + C2 + C3), tl.float32
    )
    delta = mean_own - mean_other
    mean = tl.fma(delta, n_b, mean_other)
    m2 = tl.fma(n_b, (C1 + C3) * (delta * delta), m2_other + m2_own)
    return mean, m2


@triton.jit
def _combine_counts(mean, m2, c, R: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    # cuWelfordCombine(own, other) with per-lane counts c ([1, G * N], the
    # same for every row; 0 for an empty lane: two empty lanes give an empty
    # one, an empty other leaves own).
    mean_own, mean_other = _halves(mean, R, G, N)
    m2_own, m2_other = _halves(m2, R, G, N)
    c_own, c_other = _halves(c, 1, G, N)
    c = c_other + c_own
    nonempty = c > 0
    n_b = c_own * tl.math.div_rn(1.0, tl.where(nonempty, c, 1.0))
    delta = mean_own - mean_other
    mean = tl.where(c_other != 0, tl.fma(delta, n_b, mean_other), mean_own)
    m2 = tl.fma(n_b, c_other * (delta * delta), m2_other + m2_own)
    return tl.where(nonempty, mean, 0.0), tl.where(nonempty, m2, 0.0), c


@triton.jit
def _prefix_level(mean, m2, R: tl.constexpr, G: tl.constexpr, B: tl.constexpr):
    # A level of the lane tree (lanes i and i + G / 2) when lanes [0, B) of
    # the warp hold 4 values each and the others none (B a power of 2);
    # mean and m2 may leave out lanes [B, G).
    if B * 2 > G:
        mean, m2 = _combine(mean, m2, R, 1, G, 4 * B // G)
    elif mean.shape[1] >= G:
        mean, m2 = _combine_empty(mean, m2, R, 1, G, 4)
    else:  # the other lanes are left out, all empty
        n_b = tl.full([], 4.0, tl.float32) * tl.full([], 0.25, tl.float32)
        m2 = tl.fma(n_b, 0.0 * (mean * mean), 0.0 + m2)
    return mean, m2


@triton.jit
def welford_row(mean, m2, R: tl.constexpr, N: tl.constexpr):
    """``[R, T]`` per-thread ``(mean, m2)`` of rows of ``N`` values -> ``[R]``
    per row, combined in ATen's order (``T / 32`` warps). For N <= 64, a
    power of 2, the states may hold only the ``N / 4`` threads with values."""
    T: tl.constexpr = 128 if N > 256 else 64 if N > 128 else 32  # threads(N)
    W: tl.constexpr = T // 32
    K: tl.constexpr = (N + CHUNK - 1) // CHUNK
    if N == 4 * K * T:  # every thread holds 4 K values
        mean, m2 = _combine(mean, m2, R, W, 32, 4 * K)
        mean, m2 = _combine(mean, m2, R, W, 16, 8 * K)
        mean, m2 = _combine(mean, m2, R, W, 8, 16 * K)
        mean, m2 = _combine(mean, m2, R, W, 4, 32 * K)
        mean, m2 = _combine(mean, m2, R, W, 2, 64 * K)
        if W == 4:
            mean, m2 = _combine(mean, m2, R, 1, 4, 128 * K)
        if W > 1:
            mean, m2 = _combine(mean, m2, R, 1, 2, 64 * K * W)
    elif K > 1 and N % 128 == 0:
        # each warp's threads hold 4 K values (the first WF warps) or 4 K - 4
        WF: tl.constexpr = (N % CHUNK) // 128
        mean, m2 = _combine_by_warp(mean, m2, R, 32, WF, 4 * K, 4 * K - 4)
        mean, m2 = _combine_by_warp(mean, m2, R, 16, WF, 8 * K, 8 * K - 8)
        mean, m2 = _combine_by_warp(mean, m2, R, 8, WF, 16 * K, 16 * K - 16)
        mean, m2 = _combine_by_warp(mean, m2, R, 4, WF, 32 * K, 32 * K - 32)
        mean, m2 = _combine_by_warp(mean, m2, R, 2, WF, 64 * K, 64 * K - 64)
        CF: tl.constexpr = 128 * K  # a full warp's values
        CP: tl.constexpr = 128 * K - 128
        mean, m2 = _combine_warps(
            mean,
            m2,
            R,
            CF,
            CF if WF > 1 else CP,
            CF if WF > 2 else CP,
            CP,
        )
    elif K == 1 and T == 32 and (N // 4) & (N // 4 - 1) == 0:
        # threads [0, N / 4) hold 4 values each, a power of 2 of them; the
        # states may leave out the others
        mean, m2 = _prefix_level(mean, m2, R, 32, N // 4)
        mean, m2 = _prefix_level(mean, m2, R, 16, N // 4)
        mean, m2 = _prefix_level(mean, m2, R, 8, N // 4)
        mean, m2 = _prefix_level(mean, m2, R, 4, N // 4)
        mean, m2 = _prefix_level(mean, m2, R, 2, N // 4)
    else:  # thread t holds 4 K values if it has the last chunk, else 4 K - 4
        t = tl.arange(0, T)[None, :]
        c = tl.where((K - 1) * CHUNK + 4 * t < N, 4.0 * K, 4.0 * K - 4.0)
        mean, m2, c = _combine_counts(mean, m2, c, R, W, 32)
        mean, m2, c = _combine_counts(mean, m2, c, R, W, 16)
        mean, m2, c = _combine_counts(mean, m2, c, R, W, 8)
        mean, m2, c = _combine_counts(mean, m2, c, R, W, 4)
        mean, m2, c = _combine_counts(mean, m2, c, R, W, 2)
        if W == 4:
            mean, m2, c = _combine_counts(mean, m2, c, R, 1, 4)
        if W > 1:
            mean, m2, c = _combine_counts(mean, m2, c, R, 1, 2)
    return tl.reshape(mean, [R]), tl.reshape(m2, [R])


@triton.jit
def grad_chunk(dy_w, x, mean, rstd, s1, s2, R: tl.constexpr):
    """Each thread's two input-gradient sums over a chunk: ``dy_w`` (``dy *
    weight``, or ``dy``) and ``x`` are ``[R, T, 4]`` fp32, ``mean`` and
    ``rstd`` ``[R, 1]``, ``s1`` and ``s2`` ``[R, T]``."""
    T: tl.constexpr = x.shape[1]
    d0, d1, d2, d3 = split4(dy_w, R, T)
    x0, x1, x2, x3 = split4(x, R, T)
    s1 = s1 + d0
    s2 = tl.fma(d0 * (x0 - mean), rstd, s2)
    s1 = s1 + d1
    s2 = tl.fma(d1 * (x1 - mean), rstd, s2)
    s1 = s1 + d2
    s2 = tl.fma(d2 * (x2 - mean), rstd, s2)
    s1 = s1 + d3
    s2 = tl.fma(d3 * (x3 - mean), rstd, s2)
    return s1, s2


@triton.jit
def block_sum(s, R: tl.constexpr):
    """``[R, T]`` per-thread sums -> ``[R]``: ATen's ``BlockReduceSum``
    (the warp sums pass through ``+ 0.0``, which turns -0 into +0)."""
    W: tl.constexpr = s.shape[1] // 32
    s = halving_tree(s, R, W, _WARP) + 0.0
    if W > 1:
        s = halving_tree(s, R, 1, W)
    return tl.reshape(s, [R])


@triton.jit
def input_grad(dy, n_w, x, mean, rstd, s1, s2, rcp_n):
    """ATen's input gradient, fp32: ``n_w`` is ``fl(N * weight)`` (N without
    a weight) and ``rcp_n`` is ``fl(1 / N)``; the others broadcast."""
    f = tl.fma(dy, n_w, -(s2 * ((x - mean) * rstd))) - s1
    return (rcp_n * rstd) * f
