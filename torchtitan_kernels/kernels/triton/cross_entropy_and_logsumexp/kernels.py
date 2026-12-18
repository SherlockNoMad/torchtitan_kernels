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
def _chain4(v, LANES: tl.constexpr):
    """[4 LANES] -> [LANES]: ((v[4 t] + v[4 t + 1]) + v[4 t + 2]) + v[4 t + 3]."""
    e = tl.reshape(v, [LANES, 2, 2])
    e0, e1 = tl.split(e)
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    return ((a0 + a1) + a2) + a3


@triton.jit
def _add_vectors(acc, v, LANES: tl.constexpr):
    """acc[t] + v[4 t] + v[4 t + 1] + v[4 t + 2] + v[4 t + 3], in order."""
    e = tl.reshape(v, [LANES, 2, 2])
    e0, e1 = tl.split(e)
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    return (((acc + a0) + a1) + a2) + a3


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
    lane_sums = _chain4(acc, 512)
    r = tl.reshape(lane_sums, [BH, BW // 32, 32])
    r = tl.sum(r, axis=1)
    r = tl.sum(r, axis=1)
    return tl.sum(r, axis=0)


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
):
    """Program ``cta``'s partial of logsumexp's sum (16 warps: 512 lanes,
    lane t holds elements 4 t .. 4 t + 3 of each 2048-element chunk)."""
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
        chain_a = _add_vectors(chain_a, libdevice.exp(a - mx), 512)
        chain_b = _add_vectors(chain_b, libdevice.exp(b - mx), 512)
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
        acc = _add_vectors(acc, libdevice.exp(x - mx), 1024)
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
):
    """One program per row (ctas == 1, 16 warps, V % 4 == 0, aligned
    logits): both sums from the same loads. exp(x - m') is the softmax's
    exp(x - max) wherever amax is finite (m' = max)."""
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
        chain_a = _add_vectors(chain_a, exp_a, 512)
        chain_b = _add_vectors(chain_b, exp_b, 512)
    for c in range(num_main, V, 2048):  # logsumexp's last chunks
        x = tl.load(x_row + c + offs2, mask=c + offs2 < V, other=_NEG_INF)
        acc = acc + libdevice.exp(x.to(tl.float32) - max_lse)
    for c in range(num_main, V, 1024):  # the softmax's tail
        a = tl.load(x_row + c + offs5, mask=c + offs5 < V, other=_NEG_INF)
        b = tl.load(x_row + c + 512 + offs5, mask=c + 512 + offs5 < V, other=_NEG_INF)
        chain_a = chain_a + libdevice.exp(a.to(tl.float32) - max_lse)
        chain_b = chain_b + libdevice.exp(b.to(tl.float32) - max_lse)
    sum_exp = _lse_tree(acc, BW, BH)
    softmax_sum = _softmax_tree16(chain_a, chain_b)
    _lse_outputs(row, sum_exp, amax, X, V, LABELS, LSE, CE, LSE_OUT, AMAX, IGNORE_INDEX)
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
def _partial_amax_kernel(X, V, PARTIAL_AMAX, CTAS: tl.constexpr):
    """ctas > 1: each program's amax over a contiguous slice of the row."""
    row = tl.program_id(0).to(tl.int64)
    cta = tl.program_id(1)
    x_row = X + row * V
    length = tl.cdiv(tl.cdiv(V, CTAS), 4096) * 4096
    offs = tl.arange(0, 4096)
    m = tl.full([4096], _NEG_INF, tl.float32)
    for c in range(cta * length, tl.minimum(cta * length + length, V), 4096):
        x = tl.load(x_row + c + offs, mask=c + offs < V, other=_NEG_INF)
        m = _max_propagate_nan(m, x.to(tl.float32))
    tl.store(PARTIAL_AMAX + row * CTAS + cta, tl.reduce(m, 0, _max_propagate_nan))


@triton.jit
def _partial_sum_kernel(
    X,
    V,
    PARTIAL_AMAX,
    PARTIAL_SUM,
    CTAS: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """ctas > 1: program z's partial of logsumexp's sum."""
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
        X + row * V, V, max_lse, shift, cta, CTAS, BW, BH, UNROLL
    )
    tl.store(PARTIAL_SUM + row * 32 + cta, partial)


@triton.jit
def _combine_kernel(
    X,
    V,
    PARTIAL_AMAX,
    PARTIAL_SUM,
    LABELS,
    LSE,
    CE,
    LSE_OUT,
    AMAX,
    IGNORE_INDEX: tl.constexpr,
    CTAS: tl.constexpr,
):
    """ctas > 1, one warp per row: the partials in a 32-wide halving tree."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 32)
    partial_amax = tl.load(
        PARTIAL_AMAX + row * CTAS + offs, mask=offs < CTAS, other=_NEG_INF
    )
    amax = tl.reduce(partial_amax, 0, _max_propagate_nan)
    partial = tl.load(PARTIAL_SUM + row * 32 + offs, mask=offs < CTAS, other=0.0)
    sum_exp = tl.sum(partial, axis=0)
    _lse_outputs(row, sum_exp, amax, X, V, LABELS, LSE, CE, LSE_OUT, AMAX, IGNORE_INDEX)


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


def _base_shift(pred_TV) -> int:
    """The misalignment, in elements, of the fp32 logits native's softmax
    reads: these themselves (a chunk view may start mid-vector), or a fresh,
    aligned upcast of bf16 ones."""
    if pred_TV.dtype == torch.float32:
        return pred_TV.data_ptr() % 16 // 4
    return 0


def forward(pred_TV, labels_T, *, ignore_index: int):
    """``(ce, lse_out_T, amax_T, lse_T, softmax_sum_T)``: the two outputs,
    then what ``backward`` takes. ``softmax_sum_T`` is written for aligned
    rows only (``backward`` recomputes it otherwise)."""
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
        _partial_amax_kernel[(num_tokens, ctas)](
            pred_TV, vocab_size, partial_amax, CTAS=ctas, num_warps=8, **_OPTIONS
        )
        _partial_sum_kernel[(num_tokens, ctas)](
            pred_TV,
            vocab_size,
            partial_amax,
            partial_sum,
            CTAS=ctas,
            BW=bw,
            BH=bh,
            UNROLL=unroll,
            num_warps=16,
            **_OPTIONS,
        )
        _combine_kernel[(num_tokens,)](
            pred_TV,
            vocab_size,
            partial_amax,
            partial_sum,
            labels_T,
            *outputs,
            IGNORE_INDEX=ignore_index,
            CTAS=ctas,
            num_warps=1,
            **_ASSERT_OPTIONS,
        )
        if aligned:
            _softmax_sum_kernel[(num_tokens,)](
                pred_TV,
                vocab_size,
                amax_T,
                softmax_sum_T,
                UNROLL=unroll,
                num_warps=16,
                **_OPTIONS,
            )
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
