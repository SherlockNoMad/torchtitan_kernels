# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``cross_entropy_and_logsumexp`` that match its native
reference bit for bit on the validated environment below.

Native (eager) upcasts the logits to fp32 and runs ``torch.logsumexp`` over
each row: ``m = amax(x)`` (NaN-propagating), ``m' = m`` with +-inf replaced
by 0, then ATen's generic sum (Reduce.cuh) of ``exp(x - m')`` into a fresh
tensor, ``lse = log(sum) + m'``. Then ``ce_T = where(valid, lse - x[label],
0)``, summed by ATen, and ``lse_T = where(valid, lse, 0)``. Its backward is
``softmax(x) * (G * isfinite(lse))`` (``G``, lse's gradient: the two
outputs' ``where(valid, ., 0)`` gradients added) plus ``0 + -g_ce`` at
each labeled token's label, the gather's backward (a scatter-add into zeros:
ATen's atomic add flushes a denormal ``-g_ce`` to zero, except under
deterministic algorithms, where it is index_put's plain add); the softmax is ATen's (SoftMax.cu, its row max
NaN-ignoring), ``div.rn(exp(x - max), sum)``. These kernels reproduce both
sums' orders:

- logsumexp's sum is split over ``ctas`` programs per row, 512 lanes each,
  lane ``t = x + bw * y`` (``(bw, bh, ctas)`` as the generic reduction
  picks them from T, V, the SM count and threads per SM; see
  ``_reduction_config``). The summed tensor is fresh, so a row's start is
  16-byte aligned iff ``row * V % 4 == 0``; if not (``shift`` = that
  remainder), lanes x in [shift, 4) of y = 0 in program 0 first add element
  x - shift and the row continues from the next 16-byte boundary. Lane t
  keeps 4 accumulators (one per element of a 4-vector) over the vectors
  t + 512 z + 512 ctas k of program z, in order; the leftover elements past
  the last whole vector go to lanes x < leftover of y = 0 in program 0. Each
  lane chains its 4 accumulators in order; lanes combine by a halving tree
  over x, then over y; the programs' partials by a 32-wide halving tree
  (zeros past ``ctas``).
- The softmax's sum runs over the logits themselves (a chunk view of fp32
  logits may start mid-vector): 1024 lanes; if the row's start is not
  16-byte aligned, lane t >= shift first adds element t - shift; lane t
  adds its 4-vectors t + 1024 k in order, then the tail one element per lane
  at stride 1024; a halving tree within each warp, then over the 32 warps.
  On aligned rows (V % 4 == 0 and the logits 16-byte aligned) the forward
  computes it alongside logsumexp's sum from the same loads, as 512 lanes
  that each run lanes p and p + 512's chains, and saves it for a one-pass
  backward; otherwise the backward recomputes it.
- Each label is device-asserted to be in [0, V) or the ignore index before
  it is read, as native's gather asserts.
- ce's sum over tokens is ATen's sum of the T values (Reduce.cuh, one CTA):
  below 128 values 2^floor(log2(T)) threads, thread x adding values x and
  x + threads; from 128, min(512, 2^floor(log2(T / 4))) threads, thread x
  adding element e of its 4-vectors x, x + threads, ... into accumulator e,
  then the leftover value x, then its accumulators in order; then a halving
  tree over the threads (``_token_sum``). No ce value is -0 (lse is never
  -0 and is at least the label's logit), so the kernel's masked +0 adds
  change nothing.

When ctas > 1 (on GB300: V > 130560 and at most 608 rows), two kernels
run: the first takes each program's amax over a slice of the row; the second
adds program z's partial of logsumexp's sum (its halving trees written out,
so any number of warps adds in the same order), the row's last program to
finish (a counter per row) adds the partials and writes the row's outputs,
and the last row's sums ce over tokens. When ctas == 1 a program per row
does both passes, and ATen sums ce; but a forward without the softmax's sum
on few rows (below 80, by ``_lane_split``: on GB300 V <= 130560, so
ctas == 1 at any T) splits each row's 512 lanes over P programs instead:
the first kernel takes partial amaxes as above, the second gives program p
of a row the lanes whose halving trees close before the last log2(P) steps
(``_lanes_partial_sum``), and the grid's last program to finish (one
counter) adds each row's partials by those steps, writes every row's
outputs and sums ce over tokens.

The softmax's sum only feeds the backward: the forward computes it only when
autograd records the call (``save_softmax_sum``).

Rows with infinite or NaN logits: the max is NaN-propagating, as ``amax``;
the softmax's own (NaN-ignoring) max differs only on rows whose softmax is
NaN everywhere either way (a NaN logit, or every logit -inf), and the
backward writes those rows' NaN.

Kernels are compiled without fp contraction (``enable_fp_fusion=False``)
and without flushing denormals (``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs, 2048 threads per SM), Triton 3.9.0. Native's order is a
property of torch's kernels and the compiler they are built with; other
torch builds or GPUs can change it, and logsumexp's split over programs
depends on the SM count and threads per SM.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain, tree
from torchtitan_kernels.kernels.triton.softmax_order import add_vectors

# Native's softmax takes other kernels (another order) for shorter rows.
MIN_VOCAB = 16384
# Up to here logsumexp's reduction splits a row over at most 32 programs.
MAX_VOCAB = 262144
# fp32's smallest normal: ATen's atomic add flushes smaller magnitudes to zero.
_FP32_TINY = tl.constexpr(1.1754943508222875e-38)

_NEG_INF = tl.constexpr(float("-inf"))
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# The label assert, as Inductor compiles its indirect-indexing asserts.
_ASSERT_OPTIONS = dict(debug=True, sanitize_overflow=False, **_OPTIONS)
# Launch shapes only, tuned on GB300: the partial amax's loop unrolling, and
# the partial-sum kernel's warps and loop unrolling on aligned and on
# unaligned rows (its trees are written out, so any number of warps adds in
# the same order; fewer warps fit more programs per SM).
_AMAX_UNROLL = 2
_PARTIAL_SUM_SHAPE = {True: (4, 2), False: (8, 4)}


def _reduction_config(num_tokens: int, vocab_size: int, device) -> tuple[int, int, int]:
    """``(bw, bh, ctas)``: the block shape and programs per row ATen's generic
    reduction (Reduce.cuh) picks for logsumexp's sum over contiguous fp32
    ``[T, V]`` rows, V >= MIN_VOCAB: 512 threads, ``bh`` = the largest power
    of 2 up to min(T, 16), ``bw = 512 / bh``, the row split over ``ctas``
    blocks while T blocks don't fill the GPU."""
    props = torch.cuda.get_device_properties(device)
    bh = min(1 << (num_tokens.bit_length() - 1), 16)
    bw = 512 // bh
    values_per_thread = triton.cdiv(vocab_size, 512)
    target = props.multi_processor_count * (
        props.max_threads_per_multi_processor // 512
    )
    ctas = 1
    if values_per_thread >= 256 and num_tokens <= target:
        ctas = min(
            max(triton.cdiv(target, num_tokens), triton.cdiv(values_per_thread, 256)),
            triton.cdiv(values_per_thread, 16),
        )
    return bw, bh, ctas


@triton.jit
def _max_propagate_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _row_amax(x_row, V, UNROLL: tl.constexpr):
    # The max in the logits' dtype, then upcast: exact and monotonic, so the
    # same max (a bf16 row's NaN keeps bf16's payload; only arithmetic, which
    # returns the canonical NaN, reads it).
    offs = tl.arange(0, 4096)
    m = tl.full([4096], _NEG_INF, x_row.dtype.element_ty)
    for c in tl.range(0, V, 4096, loop_unroll_factor=UNROLL):
        x = tl.load(x_row + c + offs, mask=c + offs < V, other=_NEG_INF)
        m = _max_propagate_nan(m, x)
    return tl.reduce(m, 0, _max_propagate_nan).to(tl.float32)


@triton.jit
def _lse_tree(acc, BW: tl.constexpr, BH: tl.constexpr):
    """A program's 512 lanes' accumulators [2048] -> its partial sum."""
    lane_sums = lane_chain(tl.reshape(acc, [1, 2048]), 1, 512, 4)
    r = tl.reshape(lane_sums, [BH, BW // 32, 32])
    r = tl.sum(r, axis=1)
    r = tl.sum(r, axis=1)
    return tl.sum(r, axis=0)


@triton.jit
def _lse_tree_any_warps(acc, BW: tl.constexpr, BH: tl.constexpr):
    """``_lse_tree`` written as explicit halving trees (lane t = x + BW y:
    over x, then over y), so any number of warps adds in the same order."""
    lane_sums = lane_chain(tl.reshape(acc, [1, 2048]), 1, 512, 4)
    r = tree(tl.reshape(lane_sums, [BH, BW]), BH, BW)
    return tl.sum(tree(tl.reshape(r, [1, BH]), 1, BH), axis=0)


@triton.jit
def _lse_partial_sum(
    x_row,
    V,
    max_lse,
    shift,
    cta,
    CTAS: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
    UNROLL: tl.constexpr,
    ANY_WARPS: tl.constexpr = False,
):
    """Program ``cta``'s partial of logsumexp's sum (16 warps, or any with
    ANY_WARPS: 512 lanes, lane t holds elements 4 t .. 4 t + 3 of each
    2048-element chunk)."""
    offs = tl.arange(0, 2048)
    acc = tl.zeros([2048], tl.float32)
    lane = offs // 4
    first_slot = offs % 4 == 0
    start = shift * 0
    end = V + shift * 0
    if shift > 0:
        if cta == 0:  # head: lanes x in [shift, 4) of y = 0
            head = first_slot & (lane >= shift) & (lane < 4) & (lane - shift < V)
            x = tl.load(x_row + lane - shift, mask=head, other=_NEG_INF)
            acc = acc + tl.where(head, libdevice.exp(x.to(tl.float32) - max_lse), 0.0)
        start = 4 - shift
        end = V + shift - 4
    num_vectors = end // 4
    num_chunks = tl.cdiv(num_vectors, 512)
    for j in tl.range(cta, num_chunks, CTAS, loop_unroll_factor=UNROLL):
        mask = j * 512 + lane < num_vectors
        x = tl.load(x_row + start + j * 2048 + offs, mask=mask, other=_NEG_INF)
        acc = acc + libdevice.exp(x.to(tl.float32) - max_lse)
    if cta == 0:  # leftover elements: lanes x < end % 4 of y = 0
        tail = first_slot & (lane < end - num_vectors * 4)
        x = tl.load(x_row + start + num_vectors * 4 + lane, mask=tail, other=_NEG_INF)
        acc = acc + tl.where(tail, libdevice.exp(x.to(tl.float32) - max_lse), 0.0)
    if ANY_WARPS:
        return _lse_tree_any_warps(acc, BW, BH)
    return _lse_tree(acc, BW, BH)


@triton.jit
def _lse_outputs(
    row, sum_exp, amax, X, V, LABELS, LSE, CE, LSE_OUT, AMAX, IGNORE_INDEX: tl.constexpr
):
    """lse, the per-token ce and lse outputs, and amax for the backward."""
    max_lse = tl.where(tl.abs(amax) == float("inf"), 0.0, amax)
    lse = libdevice.log(sum_exp) + max_lse
    label = tl.load(LABELS + row)
    tl.device_assert(
        (label == IGNORE_INDEX) | ((label >= 0) & (label < V)),
        "cross_entropy_and_logsumexp: label out of range",
    )
    valid = label != IGNORE_INDEX
    target = tl.load(X + row * V + tl.where(valid, label, 0)).to(tl.float32)
    tl.store(LSE + row, lse)
    tl.store(AMAX + row, amax)
    tl.store(CE + row, tl.where(valid, lse - target, 0.0))
    tl.store(LSE_OUT + row, tl.where(valid, lse, 0.0))


@triton.jit
def _softmax_tree16(chain_a, chain_b):
    """Lanes p (chain a) and p + 512 (chain b) of the 1024-lane order: warps
    w and w + 16 pair first, then a halving tree over 16."""
    warp_a = tl.sum(tl.reshape(chain_a, [16, 32]), axis=1)
    warp_b = tl.sum(tl.reshape(chain_b, [16, 32]), axis=1)
    return tl.sum(warp_a + warp_b, axis=0)


@triton.jit
def _softmax_sum16(x_row, V, mx, UNROLL: tl.constexpr):
    """The softmax's sum of exp(x - mx) over an aligned row, on 16 warps."""
    offs2 = tl.arange(0, 2048)
    offs5 = tl.arange(0, 512)
    chain_a = tl.zeros([512], tl.float32)
    chain_b = tl.zeros([512], tl.float32)
    num_main = V - V % 4096
    for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
        a = tl.load(x_row + c + offs2).to(tl.float32)
        b = tl.load(x_row + c + 2048 + offs2).to(tl.float32)
        chain_a = add_vectors(chain_a, libdevice.exp(a - mx), 512)
        chain_b = add_vectors(chain_b, libdevice.exp(b - mx), 512)
    for c in range(num_main, V, 1024):
        a = tl.load(x_row + c + offs5, mask=c + offs5 < V, other=_NEG_INF)
        b = tl.load(x_row + c + 512 + offs5, mask=c + 512 + offs5 < V, other=_NEG_INF)
        chain_a = chain_a + libdevice.exp(a.to(tl.float32) - mx)
        chain_b = chain_b + libdevice.exp(b.to(tl.float32) - mx)
    return _softmax_tree16(chain_a, chain_b)


@triton.jit
def _softmax_sum32(x_row, V, mx, shift, UNROLL: tl.constexpr):
    """The softmax's sum of exp(x - mx) over a row that may start
    ``shift`` elements past a 16-byte boundary, on 32 warps."""
    offs4 = tl.arange(0, 4096)
    offs1 = tl.arange(0, 1024)
    acc = tl.zeros([1024], tl.float32)
    start = shift * 0
    size = V + shift * 0
    if shift > 0:
        idx = offs1 - shift
        x = tl.load(x_row + idx, mask=(offs1 >= shift) & (idx < V), other=_NEG_INF)
        acc = acc + libdevice.exp(x.to(tl.float32) - mx)
        start = 1024 - shift
        size = V + shift - 1024
    num_main = size - size % 4096
    for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
        x = tl.load(x_row + start + c + offs4).to(tl.float32)
        acc = add_vectors(acc, libdevice.exp(x - mx), 1024)
    for c in range(num_main, size, 1024):
        x = tl.load(x_row + start + c + offs1, mask=c + offs1 < size, other=_NEG_INF)
        acc = acc + libdevice.exp(x.to(tl.float32) - mx)
    return tl.sum(acc, axis=0)


@triton.jit
def _softmax_sum_guard(softmax_sum, amax):
    """The softmax's sum where amax is infinite: NaN, as native's softmax is
    then NaN everywhere (+inf - +inf, or 0 / 0 for a row of -inf)."""
    return tl.where(tl.abs(amax) == float("inf"), float("nan"), softmax_sum)


@triton.jit
def _forward_aligned_kernel(
    X,
    V,
    LABELS,
    LSE,
    CE,
    LSE_OUT,
    AMAX,
    SOFTMAX_SUM,
    IGNORE_INDEX: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
    UNROLL: tl.constexpr,
    SOFTMAX: tl.constexpr,
):
    """One program per row (ctas == 1, 16 warps, V % 4 == 0, aligned
    logits): with SOFTMAX, both sums from the same loads. exp(x - m') is the
    softmax's exp(x - max) wherever amax is finite (m' = max)."""
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * V
    amax = _row_amax(x_row, V, UNROLL)
    max_lse = tl.where(tl.abs(amax) == float("inf"), 0.0, amax)
    offs2 = tl.arange(0, 2048)
    offs5 = tl.arange(0, 512)
    acc = tl.zeros([2048], tl.float32)
    chain_a = tl.zeros([512], tl.float32)
    chain_b = tl.zeros([512], tl.float32)
    num_main = V - V % 4096
    for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
        # The row's last read: evict it first.
        a = tl.load(x_row + c + offs2, eviction_policy="evict_first")
        b = tl.load(x_row + c + 2048 + offs2, eviction_policy="evict_first")
        exp_a = libdevice.exp(a.to(tl.float32) - max_lse)
        exp_b = libdevice.exp(b.to(tl.float32) - max_lse)
        acc = acc + exp_a
        acc = acc + exp_b
        if SOFTMAX:
            chain_a = add_vectors(chain_a, exp_a, 512)
            chain_b = add_vectors(chain_b, exp_b, 512)
    for c in range(num_main, V, 2048):  # logsumexp's last chunks
        x = tl.load(x_row + c + offs2, mask=c + offs2 < V, other=_NEG_INF)
        acc = acc + libdevice.exp(x.to(tl.float32) - max_lse)
    if SOFTMAX:
        for c in range(num_main, V, 1024):  # the softmax's tail
            a = tl.load(x_row + c + offs5, mask=c + offs5 < V, other=_NEG_INF)
            b = tl.load(
                x_row + c + 512 + offs5, mask=c + 512 + offs5 < V, other=_NEG_INF
            )
            chain_a = chain_a + libdevice.exp(a.to(tl.float32) - max_lse)
            chain_b = chain_b + libdevice.exp(b.to(tl.float32) - max_lse)
    sum_exp = _lse_tree(acc, BW, BH)
    if SOFTMAX:
        softmax_sum = _softmax_tree16(chain_a, chain_b)
    _lse_outputs(row, sum_exp, amax, X, V, LABELS, LSE, CE, LSE_OUT, AMAX, IGNORE_INDEX)
    if SOFTMAX:
        tl.store(SOFTMAX_SUM + row, _softmax_sum_guard(softmax_sum, amax))


@triton.jit
def _forward_unaligned_kernel(
    X,
    V,
    LABELS,
    LSE,
    CE,
    LSE_OUT,
    AMAX,
    IGNORE_INDEX: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """One program per row (ctas == 1, 16 warps): amax, then logsumexp's sum."""
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * V
    amax = _row_amax(x_row, V, UNROLL)
    max_lse = tl.where(tl.abs(amax) == float("inf"), 0.0, amax)
    shift = (row * V % 4).to(tl.int32)
    sum_exp = _lse_partial_sum(x_row, V, max_lse, shift, 0, 1, BW, BH, UNROLL)
    _lse_outputs(row, sum_exp, amax, X, V, LABELS, LSE, CE, LSE_OUT, AMAX, IGNORE_INDEX)


@triton.jit
def _partial_amax_kernel(
    X, V, PARTIAL_AMAX, COUNT, CTAS: tl.constexpr, UNROLL: tl.constexpr
):
    """ctas > 1: each program's amax over a contiguous slice of the row (in
    the logits' dtype, kept in L2 for the sum: evict_last). Also zeroes the
    partial-sum kernel's counts (each row's, then the rows done): a memset
    between the two kernels would take longer."""
    row = tl.program_id(0).to(tl.int64)
    cta = tl.program_id(1)
    if cta == 0:
        tl.store(COUNT + row, 0)
        if row == 0:
            tl.store(COUNT + tl.num_programs(0), 0)
    x_row = X + row * V
    length = tl.cdiv(tl.cdiv(V, CTAS), 4096) * 4096
    offs = tl.arange(0, 4096)
    m = tl.full([4096], _NEG_INF, X.dtype.element_ty)
    end = tl.minimum(cta * length + length, V)
    for c in tl.range(cta * length, end, 4096, loop_unroll_factor=UNROLL):
        x = tl.load(
            x_row + c + offs,
            mask=c + offs < V,
            other=_NEG_INF,
            eviction_policy="evict_last",
        )
        m = _max_propagate_nan(m, x)
    amax = tl.reduce(m, 0, _max_propagate_nan).to(tl.float32)
    tl.store(PARTIAL_AMAX + row * CTAS + cta, amax)


@triton.jit
def _tree32(v):
    """``[32]`` -> its sum as a halving tree (element i plus i + 16, then i
    plus i + 8, ...: a warp's butterfly)."""
    for i in tl.static_range(5):
        v = tl.sum(tl.reshape(v, [2, 16 >> i]), axis=0)
    return tl.sum(v, axis=0)


@triton.jit
def _token_sum(CE, T, THREADS):
    """ATen's sum of the T values at CE (fp32, T >= 1, none -0; Reduce.cuh,
    one CTA up to 2^16 values). Below 128 values a CTA of THREADS =
    2^floor(log2(T)) threads, thread x adding values x and x + THREADS;
    from 128 THREADS = min(512, 2^floor(log2(T / 4))) threads, thread x
    adding element e of vectors x, x + THREADS, ... into its accumulator e,
    then (x < T % 4) value T - T % 4 + x into accumulator 0, then its
    accumulators in order. Then a halving tree over the threads. Masked
    slots add +0, which changes no value but -0."""
    x = tl.arange(0, 512)
    if T < 128:
        a = tl.load(CE + x, mask=x < THREADS, other=0.0, cache_modifier=".cg")
        b = tl.load(
            CE + x + THREADS,
            mask=(x < THREADS) & (x + THREADS < T),
            other=0.0,
            cache_modifier=".cg",
        )
        s = a + b
    else:
        a0 = tl.zeros([512], tl.float32)
        a1 = tl.zeros([512], tl.float32)
        a2 = tl.zeros([512], tl.float32)
        a3 = tl.zeros([512], tl.float32)
        num_vectors = T // 4
        for v0 in range(0, num_vectors, THREADS):
            v = 4 * (v0 + x)
            m = (x < THREADS) & (v0 + x < num_vectors)
            a0 += tl.load(CE + v, mask=m, other=0.0, cache_modifier=".cg")
            a1 += tl.load(CE + v + 1, mask=m, other=0.0, cache_modifier=".cg")
            a2 += tl.load(CE + v + 2, mask=m, other=0.0, cache_modifier=".cg")
            a3 += tl.load(CE + v + 3, mask=m, other=0.0, cache_modifier=".cg")
        a0 += tl.load(
            CE + 4 * num_vectors + x, mask=x < T % 4, other=0.0, cache_modifier=".cg"
        )
        s = ((a0 + a1) + a2) + a3
    return tl.sum(tree(tl.reshape(s, [1, 512]), 1, 512), axis=0)


def _token_sum_threads(num_tokens):
    """``_token_sum``'s THREADS for ``num_tokens`` values."""
    if num_tokens < 128:
        return 1 << (num_tokens.bit_length() - 1)
    return min(512, 1 << ((num_tokens // 4).bit_length() - 1))


@triton.jit
def _partial_sum_kernel(
    X,
    V,
    PARTIAL_AMAX,
    PARTIAL_SUM,
    COUNT,
    LABELS,
    LSE,
    CE,
    LSE_OUT,
    AMAX,
    CE_SUM,
    T,
    SUM_THREADS,
    IGNORE_INDEX: tl.constexpr,
    CTAS: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """ctas > 1: program z's partial of logsumexp's sum; the row's last
    program adds the ctas partials by a 32-wide halving tree (zeros past
    ctas) and stores the row's outputs, and the last row's sums ce over
    tokens (``_token_sum``)."""
    row = tl.program_id(0).to(tl.int64)
    cta = tl.program_id(1)
    offs = tl.arange(0, 32)
    partial_amax = tl.load(
        PARTIAL_AMAX + row * CTAS + offs, mask=offs < CTAS, other=_NEG_INF
    )
    amax = tl.reduce(partial_amax, 0, _max_propagate_nan)
    max_lse = tl.where(tl.abs(amax) == float("inf"), 0.0, amax)
    shift = (row * V % 4).to(tl.int32)
    partial = _lse_partial_sum(
        X + row * V, V, max_lse, shift, cta, CTAS, BW, BH, UNROLL, True
    )
    tl.store(PARTIAL_SUM + row * 32 + cta, partial)
    tl.debug_barrier()
    ticket = tl.atomic_add(COUNT + row, 1, sem="acq_rel", scope="gpu")
    if ticket == CTAS - 1:
        partials = tl.load(
            PARTIAL_SUM + row * 32 + offs,
            mask=offs < CTAS,
            other=0.0,
            cache_modifier=".cg",
        )
        _lse_outputs(
            row,
            _tree32(partials),
            amax,
            X,
            V,
            LABELS,
            LSE,
            CE,
            LSE_OUT,
            AMAX,
            IGNORE_INDEX,
        )
        tl.debug_barrier()
        rows_done = tl.atomic_add(COUNT + T, 1, sem="acq_rel", scope="gpu")
        if rows_done == T - 1:
            tl.store(CE_SUM, _token_sum(CE, T, SUM_THREADS))


@triton.jit
def _lanes_partial_sum(
    x_row,
    V,
    max_lse,
    shift,
    p,
    P: tl.constexpr,
    Q: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    """ctas == 1 with a row's 512 lanes (lane t = x + BW y) split over P
    programs: program ``p``'s partial of logsumexp's sum. The last log2(P)
    halving steps of the row's tree are the ones between programs (over y,
    then, when P > BH, over x's low bits), so program p holds lanes
    x = p % Q + Q i (i < NX) of the rows y = p // Q + YP j (j < J), with
    Q = max(1, P / BH), YP = P / Q, J = BH / YP and NX = BW / Q. Each lane
    adds element e of its 4-vectors into accumulator e in order (the head
    and leftover elements as ``_lse_partial_sum`` adds them), then its 4
    accumulators in order; the program's lanes combine by halving trees
    over its x's, then over its y's. The row's CHUNKS chunks of 2048
    elements are unrolled, so the loads issue ahead of the sums."""
    YP: tl.constexpr = P // Q
    J: tl.constexpr = BH // YP
    NX: tl.constexpr = BW // Q
    i = tl.arange(0, 4 * J * NX)
    slot = i % 4
    lane = p % Q + Q * (i // 4 % NX) + BW * (p // Q + YP * (i // (4 * NX)))
    offs = 4 * lane + slot
    # head (shift > 0): lanes x in [shift, 4) of y = 0 add element x - shift
    head = (shift > 0) & (slot == 0) & (lane >= shift) & (lane < 4) & (lane - shift < V)
    x = tl.load(x_row + lane - shift, mask=head, other=_NEG_INF)
    acc = tl.where(head, libdevice.exp(x.to(tl.float32) - max_lse), 0.0)
    start = (4 - shift) % 4
    num_vectors = (V - start) // 4
    for k in tl.static_range(CHUNKS):
        mask = k * 512 + lane < num_vectors
        x = tl.load(x_row + start + k * 2048 + offs, mask=mask, other=_NEG_INF)
        acc = acc + libdevice.exp(x.to(tl.float32) - max_lse)
    # leftover elements: lanes x < (V - start) % 4 of y = 0
    tail = (slot == 0) & (lane < V - start - num_vectors * 4)
    x = tl.load(x_row + start + num_vectors * 4 + lane, mask=tail, other=_NEG_INF)
    acc = acc + tl.where(tail, libdevice.exp(x.to(tl.float32) - max_lse), 0.0)
    s = tree(lane_chain(tl.reshape(acc, [J, 4 * NX]), J, NX, 4), J, NX)
    return tl.sum(tree(tl.reshape(s, [1, J]), 1, J), axis=0)


@triton.jit
def _lanes_sum_kernel(
    X,
    V,
    PARTIAL_AMAX,
    PARTIAL_SUM,
    COUNT,
    LABELS,
    LSE,
    CE,
    LSE_OUT,
    AMAX,
    CE_SUM,
    T,
    IGNORE_INDEX: tl.constexpr,
    CTAS: tl.constexpr,
    P: tl.constexpr,
    Q: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
    CHUNKS: tl.constexpr,
    ROWS: tl.constexpr,
):
    """ctas == 1 with few rows (T < 128; grid T x P): program p adds its
    lanes' partial of logsumexp's sum (``_lanes_partial_sum``, the row's max
    from CTAS partial maxes), and each row's program 0 stores the max and
    its label's logit. The grid's last program to finish (one counter)
    adds each row's P partials by the tree's last steps and stores every
    row's outputs, and sums ce over tokens in ``_token_sum``'s order from
    registers (ROWS = 2 ^ floor(log2(T)) * 2 rows, +0 past T)."""
    row = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1)
    offs = tl.arange(0, 32)
    partial_amax = tl.load(
        PARTIAL_AMAX + row * CTAS + offs, mask=offs < CTAS, other=_NEG_INF
    )
    amax = tl.reduce(partial_amax, 0, _max_propagate_nan)
    max_lse = tl.where(tl.abs(amax) == float("inf"), 0.0, amax)
    shift = (row * V % 4).to(tl.int32)
    partial = _lanes_partial_sum(
        X + row * V, V, max_lse, shift, p, P, Q, BW, BH, CHUNKS
    )
    if p == 0:
        label = tl.load(LABELS + row)
        tl.device_assert(
            (label == IGNORE_INDEX) | ((label >= 0) & (label < V)),
            "cross_entropy_and_logsumexp: label out of range",
        )
        target = tl.load(X + row * V + tl.where(label != IGNORE_INDEX, label, 0))
        tl.store(PARTIAL_SUM + T * P + row, target.to(tl.float32))
        tl.store(AMAX + row, amax)
    tl.store(PARTIAL_SUM + row * P + p, partial)
    tl.debug_barrier()
    ticket = tl.atomic_add(COUNT, 1, sem="acq_rel", scope="gpu")
    if ticket == T * P - 1:
        # The rows' partials, maxes and label logits, stored by other
        # programs (.cg).
        YP: tl.constexpr = P // Q
        rows = tl.arange(0, ROWS)
        in_rows = rows < T
        partials = tl.load(
            PARTIAL_SUM + rows[:, None] * P + tl.arange(0, P)[None, :],
            mask=in_rows[:, None],
            other=1.0,
            cache_modifier=".cg",
        )
        s = tree(tl.reshape(partials, [ROWS * YP, Q]), ROWS * YP, Q)
        sum_exp = tree(tl.reshape(s, [ROWS, YP]), ROWS, YP)
        row_amax = tl.load(AMAX + rows, mask=in_rows, other=0.0, cache_modifier=".cg")
        target = tl.load(
            PARTIAL_SUM + T * P + rows, mask=in_rows, other=0.0, cache_modifier=".cg"
        )
        label = tl.load(LABELS + rows, mask=in_rows, other=IGNORE_INDEX)
        valid = label != IGNORE_INDEX
        lse = libdevice.log(sum_exp) + tl.where(
            tl.abs(row_amax) == float("inf"), 0.0, row_amax
        )
        ce = tl.where(valid, lse - target, 0.0)
        tl.store(LSE + rows, lse, mask=in_rows)
        tl.store(CE + rows, ce, mask=in_rows)
        tl.store(LSE_OUT + rows, tl.where(valid, lse, 0.0), mask=in_rows)
        # _token_sum below 128 values: thread x of ROWS / 2 adds values x
        # and x + ROWS / 2, then a halving tree.
        pair = tl.sum(tl.reshape(ce, [2, ROWS // 2]), axis=0)
        tl.store(
            CE_SUM,
            tl.sum(tree(tl.reshape(pair, [1, ROWS // 2]), 1, ROWS // 2), axis=0),
        )


@triton.jit
def _softmax_sum_kernel(X, V, AMAX, SOFTMAX_SUM, UNROLL: tl.constexpr):
    """ctas > 1 on aligned rows: the softmax's sum, for the backward."""
    row = tl.program_id(0).to(tl.int64)
    amax = tl.load(AMAX + row)
    softmax_sum = _softmax_sum16(X + row * V, V, amax, UNROLL)
    tl.store(SOFTMAX_SUM + row, _softmax_sum_guard(softmax_sum, amax))


@triton.jit
def _grad_row_scale(
    LABELS,
    LSE,
    GRAD_CE,
    GRAD_LSE,
    row,
    IGNORE_INDEX: tl.constexpr,
    ATOMIC: tl.constexpr,
):
    """``(label, labeled, the label's term, G * isfinite(lse))``. The label's
    term is native's scatter-add of ``-grad_ce`` into zeros, ``0 + -grad_ce``;
    with ATOMIC (ATen's atomic add, ``red.add.f32``), a denormal ``-grad_ce``
    is flushed to zero first."""
    label = tl.load(LABELS + row)
    labeled = label != IGNORE_INDEX
    grad_ce = tl.where(labeled, tl.load(GRAD_CE), 0.0)
    grad_lse = tl.where(labeled, tl.load(GRAD_LSE + row), 0.0)
    lse = tl.load(LSE + row)
    scale = (grad_ce + grad_lse) * tl.where(tl.abs(lse) < float("inf"), 1.0, 0.0)
    neg_grad_ce = -grad_ce
    if ATOMIC:
        neg_grad_ce = tl.where(tl.abs(neg_grad_ce) < _FP32_TINY, 0.0, neg_grad_ce)
    return label, labeled, 0.0 + neg_grad_ce, scale


@triton.jit
def _backward_kernel(
    X,
    LABELS,
    AMAX,
    LSE,
    SOFTMAX_SUM,
    GRAD_CE,
    GRAD_LSE,
    GRAD_X,
    V,
    IGNORE_INDEX: tl.constexpr,
    ATOMIC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Aligned rows, elementwise: softmax * scale, then the label's term."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    x = tl.load(X + row * V + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.load(AMAX + row)
    softmax_sum = tl.load(SOFTMAX_SUM + row)
    label, labeled, label_term, scale = _grad_row_scale(
        LABELS, LSE, GRAD_CE, GRAD_LSE, row, IGNORE_INDEX, ATOMIC
    )
    grad_x = tl.div_rn(libdevice.exp(x - amax), softmax_sum) * scale
    grad_x = grad_x + tl.where(labeled & (offs == label), label_term, 0.0)
    tl.store(GRAD_X + row * V + offs, grad_x.to(GRAD_X.dtype.element_ty), mask=mask)


@triton.jit
def _backward_unaligned_kernel(
    X,
    LABELS,
    AMAX,
    LSE,
    GRAD_CE,
    GRAD_LSE,
    GRAD_X,
    V,
    base_shift,
    IGNORE_INDEX: tl.constexpr,
    ATOMIC: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """One program per row (32 warps): the softmax's sum, then the gradient."""
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * V
    amax = tl.load(AMAX + row)
    shift = ((base_shift + row * V) % 4).to(tl.int32)
    softmax_sum = _softmax_sum32(x_row, V, amax, shift, UNROLL)
    label, labeled, label_term, scale = _grad_row_scale(
        LABELS, LSE, GRAD_CE, GRAD_LSE, row, IGNORE_INDEX, ATOMIC
    )
    offs = tl.arange(0, 4096)
    grad_row = GRAD_X + row * V
    for c in tl.range(0, V, 4096, loop_unroll_factor=UNROLL):
        mask = c + offs < V
        x = tl.load(x_row + c + offs, mask=mask, other=0.0).to(tl.float32)
        grad_x = tl.div_rn(libdevice.exp(x - amax), softmax_sum) * scale
        grad_x = grad_x + tl.where(labeled & (c + offs == label), label_term, 0.0)
        tl.store(grad_row + c + offs, grad_x.to(GRAD_X.dtype.element_ty), mask=mask)


def covers(pred_TV, labels_T) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 or fp32 pred
    [T, V] with T >= 1 and MIN_VOCAB <= V <= MAX_VOCAB, and contiguous int64
    labels [T]."""
    return (
        pred_TV.dtype in (torch.bfloat16, torch.float32)
        and pred_TV.dim() == 2
        and labels_T.shape == (pred_TV.shape[0],)
        and labels_T.dtype == torch.int64
        and pred_TV.shape[0] >= 1
        and MIN_VOCAB <= pred_TV.shape[1] <= MAX_VOCAB
        and pred_TV.is_contiguous()
        and labels_T.is_contiguous()
    )


def _lane_split(num_tokens: int, vocab_size: int) -> tuple[int, int, int] | None:
    """``(programs, amax_programs, warps)`` per row for a forward without the
    softmax's sum on rows native doesn't split (ctas == 1) but too few, and
    long enough, that a program per row leaves the GPU idle; None (a
    program per row) otherwise. Launch shape only, tuned on GB300: where it
    runs it takes 0.4x to 0.9x the time of a program per row (the kernels'
    time after an L2 flush) and 0.4x to 0.93x back to back in a CUDA graph;
    nearer the bound a program per row wins back to back."""
    if num_tokens >= 100 or vocab_size * (100 - num_tokens) < 5 * 2**19:
        return None
    if num_tokens <= 8:
        return 32, 32, 2
    return 16, (32 if num_tokens <= 32 else 16), 4


def _base_shift(pred_TV) -> int:
    """The misalignment, in elements, of the fp32 logits native's softmax
    reads: these themselves (a chunk view may start mid-vector), or a fresh,
    aligned upcast of bf16 ones."""
    if pred_TV.dtype == torch.float32:
        return pred_TV.data_ptr() % 16 // 4
    return 0


def forward(pred_TV, labels_T, *, ignore_index: int, save_softmax_sum: bool):
    """``(ce, lse_out_T, amax_T, lse_T, softmax_sum_T)``: the two outputs,
    then what ``backward`` takes. ``softmax_sum_T`` is written for aligned
    rows only and only with ``save_softmax_sum`` (``backward`` recomputes it
    otherwise; a call that no backward follows needn't save it)."""
    num_tokens, vocab_size = pred_TV.shape
    f32 = dict(device=pred_TV.device, dtype=torch.float32)
    lse_T, ce_T, lse_out_T, amax_T, softmax_sum_T = (
        torch.empty(num_tokens, **f32) for _ in range(5)
    )
    bw, bh, ctas = _reduction_config(num_tokens, vocab_size, pred_TV.device)
    aligned = vocab_size % 4 == 0 and _base_shift(pred_TV) == 0
    # Launch shape only: tuned on GB300.
    unroll = 4 if aligned else 1
    outputs = (lse_T, ce_T, lse_out_T, amax_T)
    split = None
    if ctas == 1 and not save_softmax_sum:
        split = _lane_split(num_tokens, vocab_size)
    if split is not None:
        programs, amax_programs, warps = split
        partial_amax = torch.empty(num_tokens, amax_programs, **f32)
        # Each program's partial, then each row's label logit.
        partial_sum = torch.empty(num_tokens * (programs + 1), **f32)
        # Programs past their partial sum (the amax kernel zeroes it).
        count = torch.empty(num_tokens + 1, device=pred_TV.device, dtype=torch.int32)
        ce = torch.empty((), **f32)
        _partial_amax_kernel[(num_tokens, amax_programs)](
            pred_TV,
            vocab_size,
            partial_amax,
            count,
            CTAS=amax_programs,
            UNROLL=_AMAX_UNROLL,
            num_warps=8,
            **_OPTIONS,
        )
        _lanes_sum_kernel[(num_tokens, programs)](
            pred_TV,
            vocab_size,
            partial_amax,
            partial_sum,
            count,
            labels_T,
            *outputs,
            ce,
            num_tokens,
            IGNORE_INDEX=ignore_index,
            CTAS=amax_programs,
            P=programs,
            Q=max(1, programs // bh),
            BW=bw,
            BH=bh,
            CHUNKS=triton.cdiv(vocab_size, 2048),
            ROWS=2 * _token_sum_threads(num_tokens),
            num_warps=warps,
            **_ASSERT_OPTIONS,
        )
        return ce, lse_out_T, amax_T, lse_T, softmax_sum_T
    if ctas == 1 and aligned:
        _forward_aligned_kernel[(num_tokens,)](
            pred_TV,
            vocab_size,
            labels_T,
            *outputs,
            softmax_sum_T,
            IGNORE_INDEX=ignore_index,
            BW=bw,
            BH=bh,
            # Launch shape only: unrolled, the loops take more registers
            # and leave fewer programs per SM (tuned on GB300).
            UNROLL=1,
            SOFTMAX=save_softmax_sum,
            num_warps=16,
            **_ASSERT_OPTIONS,
        )
    elif ctas == 1:
        _forward_unaligned_kernel[(num_tokens,)](
            pred_TV,
            vocab_size,
            labels_T,
            *outputs,
            IGNORE_INDEX=ignore_index,
            BW=bw,
            BH=bh,
            UNROLL=unroll,
            num_warps=16,
            # Launch shape only: 32 registers (no spills) keep four programs
            # per SM on GB300; the label assert's code otherwise takes up to
            # 37 and leaves three, 10% slower at V = 200058.
            maxnreg=32,
            **_ASSERT_OPTIONS,
        )
    else:
        partial_amax = torch.empty(num_tokens, ctas, **f32)
        partial_sum = torch.empty(num_tokens, 32, **f32)
        # Each row's programs past their partial sum, then the rows done.
        count = torch.empty(num_tokens + 1, device=pred_TV.device, dtype=torch.int32)
        ce = torch.empty((), **f32)
        warps, sum_unroll = _PARTIAL_SUM_SHAPE[aligned]
        _partial_amax_kernel[(num_tokens, ctas)](
            pred_TV,
            vocab_size,
            partial_amax,
            count,
            CTAS=ctas,
            UNROLL=_AMAX_UNROLL,
            num_warps=8,
            **_OPTIONS,
        )
        _partial_sum_kernel[(num_tokens, ctas)](
            pred_TV,
            vocab_size,
            partial_amax,
            partial_sum,
            count,
            labels_T,
            *outputs,
            ce,
            num_tokens,
            _token_sum_threads(num_tokens),
            IGNORE_INDEX=ignore_index,
            CTAS=ctas,
            BW=bw,
            BH=bh,
            UNROLL=sum_unroll,
            num_warps=warps,
            **_ASSERT_OPTIONS,
        )
        if aligned and save_softmax_sum:
            _softmax_sum_kernel[(num_tokens,)](
                pred_TV,
                vocab_size,
                amax_T,
                softmax_sum_T,
                UNROLL=unroll,
                num_warps=16,
                **_OPTIONS,
            )
        return ce, lse_out_T, amax_T, lse_T, softmax_sum_T
    # ATen's sum over tokens, as native's.
    return ce_T.sum(), lse_out_T, amax_T, lse_T, softmax_sum_T


def backward(
    grad_ce,
    grad_lse_T,
    pred_TV,
    labels_T,
    amax_T,
    lse_T,
    softmax_sum_T,
    *,
    ignore_index: int,
):
    """``pred_TV``'s gradient for the outputs' gradients."""
    num_tokens, vocab_size = pred_TV.shape
    grad_TV = torch.empty_like(pred_TV)
    grad_ce, grad_lse_T = grad_ce.contiguous(), grad_lse_T.contiguous()
    base_shift = _base_shift(pred_TV)
    # Native's gather backward adds with atomics unless deterministic
    # algorithms are on.
    atomic = not torch.are_deterministic_algorithms_enabled()
    if vocab_size % 4 == 0 and base_shift == 0:
        # Launch shape only: tuned on GB300.
        block = 4096
        _backward_kernel[(num_tokens, triton.cdiv(vocab_size, block))](
            pred_TV,
            labels_T,
            amax_T,
            lse_T,
            softmax_sum_T,
            grad_ce,
            grad_lse_T,
            grad_TV,
            vocab_size,
            IGNORE_INDEX=ignore_index,
            ATOMIC=atomic,
            BLOCK=block,
            num_warps=4,
            **_OPTIONS,
        )
    else:
        _backward_unaligned_kernel[(num_tokens,)](
            pred_TV,
            labels_T,
            amax_T,
            lse_T,
            grad_ce,
            grad_lse_T,
            grad_TV,
            vocab_size,
            base_shift,
            IGNORE_INDEX=ignore_index,
            ATOMIC=atomic,
            UNROLL=1,
            num_warps=32,
            **_OPTIONS,
        )
    return grad_TV
