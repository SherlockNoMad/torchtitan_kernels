# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``cross_entropy_loss`` that match its native reference
bit for bit on the validated environment below.

Native (eager) upcasts the logits to fp32 and runs log_softmax over each row
(ATen's SoftMax.cu), then nll_loss, which sums the labeled tokens' negated
log-probs (Loss.cu). Its backward is nll_loss's backward (``-g`` at each
labeled token's label, 0 elsewhere) and log_softmax's. These kernels compute
the log-probs only where the loss reads them and reproduce native's
arithmetic order:

- Forward, per row (native's 1024 lanes):
  - ``max``: the largest non-NaN logit, starting from the lowest finite fp32
    (a row of -inf has max -FLT_MAX), so NaNs never become the max. It
    compares the logits in their own dtype (exact for bf16, whose fp32 value
    orders the same) and takes any order.
  - ``sum = sum(exp(x - max))``: if the row's start in the fp32 logits is not
    16-byte aligned (``shift`` = its offset in elements mod 4, nonzero), lane
    t >= shift first adds element t - shift and the row continues from the
    next 16-byte boundary. Then lane t adds its 4-vectors t, t + 1024,
    t + 2048, ... (each vector's 4 elements in order), then the tail of
    fewer than 4096 elements one element per lane at stride 1024. Lanes
    combine by a halving tree within each warp of 32, then over the 32 warp
    sums.
  - The label's log-prob ``(x[label] - max) - log(sum)``, after a device
    assert that each label is in [0, V) or the ignore index, as native's
    nll_loss asserts.
- The loss, nll_loss's sum over tokens (Loss.cu: one block of n = 2 ^
  round(log2(T / 16)) threads, clamped to [32, 1024]): thread i subtracts
  the labeled log-probs of rows i, i + n, i + 2 n, ... from +0 in order,
  then the threads combine by a halving tree. Up to 1024 rows the forward
  kernel adds it itself (the last row to finish), from each row's term (its
  log-prob, or +0 on an ignored row: a thread's sum starts at +0 and is
  never -0, so subtracting +0 leaves it as skipping the row does); past
  that, nll_loss runs on the terms with every target 0.
- Backward, elementwise: ``fma(-exp((x - max) - log(sum)), s, g_label)``
  with ``s = -g`` on a labeled row (0 on an ignored one) and ``g_label = -g``
  at the label (0 elsewhere), as native's log_softmax backward rounds it
  (its multiply and subtraction contracted to one fma).

Three forward kernels compute the same values, the lanes' sums in the same
order:

- ``_forward_kernel``, a program of 1024 lanes per row: many bf16 rows.
  It reads each row twice: the max pass loads it with L2's evict_last
  priority and the sum pass with evict_first, so the sum pass finds the row
  in L2 while the rows in flight fit there (two programs per SM: bf16 rows
  do, fp32 rows of 200k logits don't). Past 1.5 fp32 rows per SM the max
  pass reads each row's chunks last to first, software-pipelined, so the sum
  pass finds its first chunks still in L2. The max is needed before any
  ``exp(x - max)``, so a bitwise forward reads each row twice. On fp32 rows
  the second read mostly comes from DRAM, about 1.5-1.6x the time of
  ``torch.compile``'s single pass (an online softmax, in another order).
  bf16 logits load as int32 pairs where they are 4-byte aligned.
- ``_split_forward_kernel``, G = 8 programs per row, each holding 128 of
  native's lanes (lane t's vectors stay lane t's): few rows (where a program
  per row leaves most SMs idle) that the small kernel doesn't take, fp32
  among them. Its grid is persistent (as many programs as fit on the SMs at
  once, at most 8 per SM). Each program publishes its lanes' max and waits
  for its group's G (a counter per row),
  takes their max, sums its lanes, and stores its 4 warp sums; the group's
  last program (a second counter) adds the row's 32 warp sums with the same
  halving tree. Since a group's programs wait on each other, the kernel is
  a cooperative launch (``launch_cooperative_grid``): the driver starts the
  whole grid at once, also while other kernels (collectives on other
  streams) hold SMs, and the grid is sized to the driver's limit for it
  (its occupancy per SM times the SMs). Loads are software-pipelined
  (``tl.range(num_stages=...)``).
- ``_small_forward_kernel``, up to 64 bf16 rows of V % 4 == 0 (the RL
  generator's batches): G programs per row, one row each, also a cooperative
  launch. Each holds its lanes' slice of the row in registers from the max
  to the sum (up to KR of its chunks; the rest it reads again), and with
  H = 2 threads per lane both compute exps, then the lane's chain runs in
  two steps. The row's programs exchange their max through a slot each, and
  the grid's last program finishes every row and adds the loss. The launch
  shape (G, H, KR) is the first of a list whose grid fits on the GPU at
  once (the driver's occupancy for the compiled kernel).

Kernels are compiled without fp contraction (``enable_fp_fusion=False``,
native's contractions are explicit ``tl.fma``) and without flushing
denormals (``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Native's order is a property of torch's
kernels and the compiler they are built with; other torch builds or GPUs can
change it.
"""

import functools
import math

import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cuda_driver
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.softmax_order import add_vectors

# Native's log_softmax takes other kernels (another order) for shorter rows.
MIN_VOCAB = 16384

_FP32_LOWEST = tl.constexpr(-3.4028234663852886e38)
# nll_loss's sum (_nll_sum) loads this many of each thread's terms at once.
_NLL_UNROLL = tl.constexpr(16)
_NEG_INF = tl.constexpr(float("-inf"))
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _chunk_max(m, p):
    """``m`` after the 4096 elements at ``p``, compared in the logits' dtype
    (exact; the max ignores NaNs). evict_last keeps them in L2 for the sum."""
    x = tl.load(p + tl.arange(0, 4096), eviction_policy="evict_last")
    return tl.maximum(m, x)


@triton.jit
def _chunks_max(m, p, num_main, UNROLL: tl.constexpr, STAGES: tl.constexpr):
    """``m`` after the whole 4096-element chunks at ``p``. With ``STAGES``
    (fp32 rows) it reads them last to first, software-pipelined: the sum
    pass, which reads them first to last, then finds its first chunks still
    in L2. Max takes any order."""
    if STAGES > 0:
        chunks = num_main // 4096
        for i in tl.range(0, chunks, num_stages=STAGES):
            m = _chunk_max(m, p + (chunks - 1 - i) * 4096)
    else:
        for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
            m = _chunk_max(m, p + c)
    return m


@triton.jit
def _row_max(x_row, V, UNROLL: tl.constexpr, STAGES: tl.constexpr):
    """The max of a 16-byte-aligned row: its whole 4096-element chunks, then
    the rest. Max takes any order."""
    offs = tl.arange(0, 4096)
    num_main = V - V % 4096
    m = tl.full([4096], _NEG_INF, x_row.dtype.element_ty)
    m = _chunks_max(m, x_row, num_main, UNROLL, STAGES)
    x = tl.load(x_row + num_main + offs, mask=num_main + offs < V, other=_NEG_INF)
    mx = tl.maximum(tl.max(m, axis=0).to(tl.float32), tl.max(x.to(tl.float32), axis=0))
    return tl.maximum(mx, _FP32_LOWEST)


@triton.jit
def _row_max_unaligned(
    x_row, body, V, head, UNROLL: tl.constexpr, STAGES: tl.constexpr
):
    """The max of a row that starts mid-vector: its vectors from the first
    16-byte boundary (``body``, ``head`` elements in), then the < 4 elements
    before it and the < 4 after its last whole vector. Max takes any order."""
    offs = tl.arange(0, 4096)
    size = (V - head) // 4 * 4  # whole vectors from body
    num_main = size - size % 4096
    m = tl.full([4096], _NEG_INF, x_row.dtype.element_ty)
    m = _chunks_max(m, body, num_main, UNROLL, STAGES)
    x = tl.load(body + num_main + offs, mask=num_main + offs < size, other=_NEG_INF)
    e = tl.arange(0, 8)
    idx = tl.where(e < 4, e, head + size + e - 4)
    edge = tl.load(x_row + idx, mask=tl.where(e < 4, e < head, idx < V), other=_NEG_INF)
    mx = tl.maximum(tl.max(m, axis=0).to(tl.float32), tl.max(x.to(tl.float32), axis=0))
    mx = tl.maximum(mx, tl.max(edge.to(tl.float32), axis=0))
    return tl.maximum(mx, _FP32_LOWEST)


@triton.jit
def _add_chunk(acc, p, mx, LANES: tl.constexpr, WORDS: tl.constexpr):
    """``acc`` after each lane t's 4-vector (elements 4 t .. 4 t + 3, in
    order) of the 4 LANES elements at ``p``, their last read (evict_first).
    With WORDS (bf16 logits at a 4-byte-aligned address), they load as int32
    pairs: element 2 w is word w's low half, 2 w + 1 its high half, and a
    bf16's fp32 value is its bits shifted up 16 (one instruction per
    element)."""
    if WORDS:
        w = tl.load(
            p.to(tl.pointer_type(tl.int32)) + tl.arange(0, 2 * LANES),
            eviction_policy="evict_first",
        )
        w0, w1 = tl.split(tl.reshape(w, [LANES, 2]))
        a0 = (w0 << 16).to(tl.float32, bitcast=True)
        a1 = (w0 & -65536).to(tl.float32, bitcast=True)
        a2 = (w1 << 16).to(tl.float32, bitcast=True)
        a3 = (w1 & -65536).to(tl.float32, bitcast=True)
        acc = acc + libdevice.exp(a0 - mx)
        acc = acc + libdevice.exp(a1 - mx)
        acc = acc + libdevice.exp(a2 - mx)
        return acc + libdevice.exp(a3 - mx)
    else:
        x = tl.load(p + tl.arange(0, 4 * LANES), eviction_policy="evict_first")
        return add_vectors(acc, libdevice.exp(x.to(tl.float32) - mx), LANES)


@triton.jit
def _row_sum_exp(
    x_row,
    body,
    V,
    mx,
    shift,
    ALIGNED: tl.constexpr,
    UNROLL: tl.constexpr,
    WORDS: tl.constexpr,
):
    """sum(exp(x - mx)) over a row in the 1024-lane order (32 warps). On a row
    that starts mid-vector, ``body`` points at the row's element ``start``
    (a 16-byte boundary), so the 4-vector loads stay vectorized."""
    offs1 = tl.arange(0, 1024)
    acc = tl.zeros([1024], tl.float32)
    if ALIGNED:  # every row starts 16-byte aligned: vectorized loads
        num_main = V - V % 4096
        for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
            acc = _add_chunk(acc, x_row + c, mx, 1024, WORDS)
        for c in range(num_main, V, 1024):
            x = tl.load(x_row + c + offs1, mask=c + offs1 < V, other=_NEG_INF)
            acc = acc + libdevice.exp(x.to(tl.float32) - mx)
    else:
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
            acc = _add_chunk(acc, body + c, mx, 1024, WORDS)
        for c in range(num_main, size, 1024):
            x = tl.load(
                x_row + start + c + offs1, mask=c + offs1 < size, other=_NEG_INF
            )
            acc = acc + libdevice.exp(x.to(tl.float32) - mx)
    return tl.sum(acc, axis=0)


@triton.jit
def _finish_row(
    x_row,
    LABELS,
    MAX,
    LOG_SUM,
    TERM,
    row,
    V,
    mx,
    log_sum,
    IGNORE_INDEX: tl.constexpr,
):
    """Store the row's max, ``log(sum)`` and nll_loss's term (its label's
    log-prob, +0 on an ignored row), after a device assert that the label is
    in [0, V) or the ignore index, as native's nll_loss asserts."""
    label = tl.load(LABELS + row)
    tl.device_assert(
        (label == IGNORE_INDEX) | ((label >= 0) & (label < V)),
        "cross_entropy_loss: label out of range",
    )
    ignored = label == IGNORE_INDEX
    label = tl.where(ignored, 0, label)
    label_logprob = (tl.load(x_row + label).to(tl.float32) - mx) - log_sum
    tl.store(MAX + row, mx)
    tl.store(LOG_SUM + row, log_sum)
    tl.store(TERM + row, tl.where(ignored, 0.0, label_logprob))


@triton.jit
def _nll_sum(TERM, LOSS, T, NLL_THREADS: tl.constexpr, NLL_LOG2: tl.constexpr):
    """nll_loss's sum of the T rows' terms (Loss.cu: one block of
    NLL_THREADS threads): thread i subtracts terms i, i + NLL_THREADS, ...
    from +0 in order, then the threads combine by a halving tree. An ignored
    row's term is +0: a thread's sum is never -0 (+0 - x isn't, and x - x
    is +0), so subtracting +0 leaves it, as nll_loss skipping the row does.
    The terms were stored by other programs (``.cg``)."""
    i = tl.arange(0, NLL_THREADS)
    nll = tl.zeros([NLL_THREADS], tl.float32)
    for r0 in range(0, T, _NLL_UNROLL * NLL_THREADS):
        for j in tl.static_range(_NLL_UNROLL):
            r = r0 + j * NLL_THREADS + i
            nll = nll - tl.load(TERM + r, mask=r < T, other=0.0, cache_modifier=".cg")
    for j in tl.static_range(NLL_LOG2):
        nll = tl.sum(tl.reshape(nll, [2, NLL_THREADS >> (j + 1)]), axis=0)
    tl.store(LOSS, tl.sum(nll, axis=0))


@triton.jit
def _last_sums_loss(
    COUNT, TERM, LOSS, T, NUM, NLL_THREADS: tl.constexpr, NLL_LOG2: tl.constexpr
):
    """After this program stored its rows' terms: the last of the NUM
    programs that store them sums the loss (``_nll_sum``)."""
    tl.debug_barrier()
    ticket = tl.atomic_add(COUNT, 1, sem="acq_rel", scope="gpu")
    if ticket == NUM - 1:
        _nll_sum(TERM, LOSS, T, NLL_THREADS, NLL_LOG2)


@triton.jit
def _forward_kernel(
    X,
    X_ALIGNED,
    LABELS,
    MAX,
    LOG_SUM,
    TERM,
    LOSS,
    COUNT,
    T,
    V,
    base_shift,
    IGNORE_INDEX: tl.constexpr,
    ALIGNED: tl.constexpr,
    UNROLL_MAX: tl.constexpr,
    UNROLL_SUM: tl.constexpr,
    MAX_STAGES: tl.constexpr,
    WORDS: tl.constexpr,
    SUM_LOSS: tl.constexpr,
    NLL_THREADS: tl.constexpr,
    NLL_LOG2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * V
    shift = ((base_shift + row * V) % 4).to(tl.int32)
    if ALIGNED:
        mx = _row_max(x_row, V, UNROLL_MAX, MAX_STAGES)
        body = x_row
    else:
        # X_ALIGNED is the 16-byte boundary base_shift elements before X, so
        # element e of the row is at X_ALIGNED + base_shift + row * V + e, and
        # its 16-byte boundaries are the multiples of 4 of that offset.
        head = (4 - shift) % 4
        mx = _row_max_unaligned(
            x_row,
            X_ALIGNED + tl.multiple_of(base_shift + row * V + head, 4),
            V,
            head,
            UNROLL_MAX,
            MAX_STAGES,
        )
        start = tl.where(shift > 0, 1024 - shift, 0)
        body = X_ALIGNED + tl.multiple_of(base_shift + row * V + start, 4)
    log_sum = libdevice.log(
        _row_sum_exp(x_row, body, V, mx, shift, ALIGNED, UNROLL_SUM, WORDS)
    )
    _finish_row(x_row, LABELS, MAX, LOG_SUM, TERM, row, V, mx, log_sum, IGNORE_INDEX)
    if SUM_LOSS:
        _last_sums_loss(COUNT, TERM, LOSS, T, T, NLL_THREADS, NLL_LOG2)


@triton.jit
def _halving_tree(v, W: tl.constexpr):
    """``[W, 32]`` -> ``[W]``: each row's sum as a halving tree (element i
    plus i + 16, then i plus i + 8, ...: a warp's butterfly), one add per
    pair."""
    for i in tl.static_range(5):
        v = tl.sum(tl.reshape(v, [W, 2, 16 >> i]), axis=1)
    return tl.reshape(v, [W])


@triton.jit
def _split_forward_kernel(
    X,
    X_ALIGNED,
    LABELS,
    MAX,
    LOG_SUM,
    TERM,
    LOSS,
    PMAX,
    PSUM,
    COUNT,
    T,
    V,
    base_shift,
    IGNORE_INDEX: tl.constexpr,
    ALIGNED: tl.constexpr,
    G: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    WORDS: tl.constexpr,
    SUM_LOSS: tl.constexpr,
    NLL_THREADS: tl.constexpr,
    NLL_LOG2: tl.constexpr,
):
    """G programs per row, persistent: program k of group g holds native's
    lanes k L .. k L + L - 1 (L = 1024 / G) of rows g, g + groups,
    g + 2 groups, ..., one row at a time."""
    L: tl.constexpr = 1024 // G
    W: tl.constexpr = L // 32
    pid = tl.program_id(0)
    k = pid % G
    group = pid // G
    num_groups = tl.num_programs(0) // G
    l0 = k * L
    lanes = l0 + tl.arange(0, L)
    vec = 4 * l0 + tl.arange(0, 4 * L)
    for r in range(group, T, num_groups):
        row = r.to(tl.int64)
        x_row = X + row * V
        if ALIGNED:
            body = x_row
            start = 0
            size = V
        else:
            # As in _forward_kernel: the row continues from its first
            # 16-byte boundary in the fp32 logits after its first 1024 - shift
            # elements, one per lane.
            shift = ((base_shift + row * V) % 4).to(tl.int32)
            start = tl.where(shift > 0, 1024 - shift, 0)
            size = V - start
            body = X_ALIGNED + tl.multiple_of(base_shift + row * V + start, 4)
        num_main = size - size % 4096
        # -- this program's lanes' max (any order), then the row's
        m = tl.full([4 * L], _NEG_INF, X.dtype.element_ty)
        for c in tl.range(0, num_main, 4096, num_stages=NUM_STAGES):
            x = tl.load(body + c + vec, eviction_policy="evict_last")
            m = tl.maximum(m, x)
        mt = tl.full([L], _NEG_INF, X.dtype.element_ty)
        for c in range(num_main, size, 1024):
            x = tl.load(
                x_row + start + c + lanes,
                mask=c + lanes < size,
                other=_NEG_INF,
                eviction_policy="evict_last",
            )
            mt = tl.maximum(mt, x)
        if not ALIGNED:
            idx = lanes - shift
            x = tl.load(
                x_row + idx,
                mask=(shift > 0) & (lanes >= shift) & (idx < V),
                other=_NEG_INF,
                eviction_policy="evict_last",
            )
            mt = tl.maximum(mt, x)
        pmax = tl.maximum(
            tl.max(m, axis=0).to(tl.float32), tl.max(mt, axis=0).to(tl.float32)
        )
        tl.store(PMAX + row * G + k, pmax)
        tl.debug_barrier()
        tl.atomic_add(COUNT + 2 * row, 1, sem="release", scope="gpu")
        tl.atomic_poll(COUNT + 2 * row, G)
        pm = tl.load(PMAX + row * G + tl.arange(0, G), cache_modifier=".cg")
        mx = tl.maximum(tl.max(pm, axis=0), _FP32_LOWEST)
        # -- this program's lanes' sums in native's per-lane order
        acc = tl.zeros([L], tl.float32)
        if not ALIGNED:
            idx = lanes - shift
            x = tl.load(
                x_row + idx,
                mask=(shift > 0) & (lanes >= shift) & (idx < V),
                other=_NEG_INF,
            )
            acc = acc + libdevice.exp(x.to(tl.float32) - mx)
        for c in tl.range(0, num_main, 4096, num_stages=NUM_STAGES):
            acc = _add_chunk(acc, body + c + 4 * l0, mx, L, WORDS)
        for c in range(num_main, size, 1024):
            x = tl.load(
                x_row + start + c + lanes, mask=c + lanes < size, other=_NEG_INF
            )
            acc = acc + libdevice.exp(x.to(tl.float32) - mx)
        # -- warp sums; the group's last program adds the row's 32
        wsum = _halving_tree(tl.reshape(acc, [W, 32]), W)
        tl.store(PSUM + row * 32 + k * W + tl.arange(0, W), wsum)
        tl.debug_barrier()
        ticket = tl.atomic_add(COUNT + 2 * row + 1, 1, sem="acq_rel", scope="gpu")
        if ticket == G - 1:
            s = tl.load(PSUM + row * 32 + tl.arange(0, 32), cache_modifier=".cg")
            total = tl.sum(_halving_tree(tl.reshape(s, [1, 32]), 1), axis=0)
            _finish_row(
                x_row,
                LABELS,
                MAX,
                LOG_SUM,
                TERM,
                row,
                V,
                mx,
                libdevice.log(total),
                IGNORE_INDEX,
            )
            if SUM_LOSS:
                _last_sums_loss(COUNT + 2 * T, TERM, LOSS, T, T, NLL_THREADS, NLL_LOG2)


@triton.jit
def _lane_elements(v, H: tl.constexpr, L: tl.constexpr):
    """``[H, 4 L]`` -> elements 4 t, 4 t + 1, 4 t + 2 and 4 t + 3 of each
    lane t, each ``[H, L]``."""
    e0, e1 = tl.split(tl.reshape(v, [H, L, 2, 2]))
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    return a0, a1, a2, a3


@triton.jit
def _small_forward_kernel(
    X,
    LABELS,
    MAX,
    LOG_SUM,
    TERM,
    LOSS,
    SLOT,
    XLABEL,
    PSUM,
    COUNT,
    T,
    V,
    IGNORE_INDEX: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    NM: tl.constexpr,
    KR: tl.constexpr,
    NTAIL: tl.constexpr,
    UNROLL: tl.constexpr,
    NLL_THREADS: tl.constexpr,
    NLL_LOG2: tl.constexpr,
):
    """Few bf16 rows, 16-byte aligned: G programs per row, one row each,
    each holding L = 1024 / G of native's lanes with H threads per lane.

    Lane t's 4-vectors are t + 1024 c for the row's NM whole chunks c
    (4096 elements), then its tail elements at stride 1024. The first KR
    chunks stay in registers from the max to the sum (one read); the rest
    (KR < NM, then H = 1) are read again for the sum. Thread h of a lane
    holds chunks h CPH .. h CPH + CPH - 1 (CPH = KR / H, rounded up) and
    computes their exps; the lane's chain then runs in H steps: step p adds
    each thread's exps to the sum so far, and thread p's result carries on.
    A row's programs exchange their max through a slot each (1 << 32 | the
    max's bits), and the grid's last program adds every row's 32 warp sums
    (``_halving_tree``), stores the rows' outputs and sums the loss."""
    L: tl.constexpr = 1024 // G
    W: tl.constexpr = L // 32
    CPH: tl.constexpr = (KR + H - 1) // H
    pid = tl.program_id(0)
    k = pid % G
    row = (pid // G).to(tl.int64)
    l0 = k * L
    lanes = l0 + tl.arange(0, L)
    hh = tl.arange(0, H)
    offs = (hh * CPH * 4096)[:, None] + (4 * l0 + tl.arange(0, 4 * L))[None, :]
    x_row = X + row * V
    if k == 0:
        # The label's logit, for the last program (which asserts the label).
        label = tl.load(LABELS + row)
        in_range = (label >= 0) & (label < V)
        tl.store(XLABEL + row, tl.load(x_row + tl.where(in_range, label, 0)))
    # -- the lanes' max (any order)
    xs = ()
    m = tl.full([H, 4 * L], _NEG_INF, X.dtype.element_ty)
    for c in tl.static_range(CPH):
        x = tl.load(
            x_row + c * 4096 + offs, mask=(hh * CPH + c < KR)[:, None], other=_NEG_INF
        )
        xs = xs + (x,)
        m = tl.maximum(m, x)
    if KR < NM:  # then H == 1
        for c in tl.range(KR * 4096, NM * 4096, 4096, loop_unroll_factor=UNROLL):
            x = tl.load(x_row + c + offs, eviction_policy="evict_last")
            m = tl.maximum(m, x)
    ts = ()
    mt = tl.full([L], _NEG_INF, X.dtype.element_ty)
    for j in tl.static_range(NTAIL):
        off = NM * 4096 + j * 1024 + lanes
        xt = tl.load(x_row + off, mask=off < V, other=_NEG_INF)
        ts = ts + (xt,)
        mt = tl.maximum(mt, xt)
    pmax = tl.maximum(
        tl.max(tl.max(m, axis=1), axis=0).to(tl.float32),
        tl.max(mt, axis=0).to(tl.float32),
    )
    # -- the row's max: publish this program's, wait for the row's G
    bits = pmax.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    tl.atomic_xchg(SLOT + row * G + k, (1 << 32) | bits, sem="relaxed", scope="gpu")
    slots = tl.load(SLOT + row * G + tl.arange(0, G), volatile=True)
    while tl.min(slots >> 32, axis=0) == 0:
        slots = tl.load(SLOT + row * G + tl.arange(0, G), volatile=True)
    pm = (slots & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    mx = tl.maximum(tl.max(pm, axis=0), _FP32_LOWEST)
    # -- every thread's exps, then the lanes' chains in H steps
    es = ()
    for c in tl.static_range(CPH):
        a0, a1, a2, a3 = _lane_elements(xs[c], H, L)
        es = es + (
            libdevice.exp(a0.to(tl.float32) - mx),
            libdevice.exp(a1.to(tl.float32) - mx),
            libdevice.exp(a2.to(tl.float32) - mx),
            libdevice.exp(a3.to(tl.float32) - mx),
        )
    acc = tl.zeros([H, L], tl.float32)
    for p in tl.static_range(H):
        for q in tl.static_range(4 * CPH):
            acc = acc + es[q]
        # Thread p's sum (the others' +0 add exactly: sums of exps are >= +0).
        carry = tl.sum(tl.where((hh == p)[:, None], acc, 0.0), axis=0)
        acc = tl.broadcast_to(carry[None, :], [H, L])
    acc = carry
    if KR < NM:
        for c in tl.range(KR * 4096, NM * 4096, 4096, loop_unroll_factor=UNROLL):
            x = tl.load(x_row + c + offs, eviction_policy="evict_first")
            a0, a1, a2, a3 = _lane_elements(x, H, L)
            acc = acc + tl.reshape(libdevice.exp(a0.to(tl.float32) - mx), [L])
            acc = acc + tl.reshape(libdevice.exp(a1.to(tl.float32) - mx), [L])
            acc = acc + tl.reshape(libdevice.exp(a2.to(tl.float32) - mx), [L])
            acc = acc + tl.reshape(libdevice.exp(a3.to(tl.float32) - mx), [L])
    for j in tl.static_range(NTAIL):
        acc = acc + libdevice.exp(ts[j].to(tl.float32) - mx)
    # -- warp sums; the grid's last program finishes every row
    wsum = _halving_tree(tl.reshape(acc, [W, 32]), W)
    tl.store(PSUM + row * 32 + k * W + tl.arange(0, W), wsum)
    tl.debug_barrier()
    ticket = tl.atomic_add(COUNT, 1, sem="acq_rel", scope="gpu")
    if ticket == T * G - 1:
        for r0 in range(0, T, 16):
            rows = r0 + tl.arange(0, 16)
            valid = rows < T
            rslots = tl.load(
                SLOT + rows[:, None] * G + tl.arange(0, G)[None, :],
                mask=valid[:, None],
                other=0,
                cache_modifier=".cg",
            )
            rpm = (rslots & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
            rmx = tl.maximum(tl.max(rpm, axis=1), _FP32_LOWEST)
            sums = tl.load(
                PSUM + rows[:, None] * 32 + tl.arange(0, 32)[None, :],
                mask=valid[:, None],
                other=1.0,
                cache_modifier=".cg",
            )
            log_sum = libdevice.log(_halving_tree(sums, 16))
            labels = tl.load(LABELS + rows, mask=valid, other=IGNORE_INDEX)
            tl.device_assert(
                (labels == IGNORE_INDEX) | ((labels >= 0) & (labels < V)),
                "cross_entropy_loss: label out of range",
            )
            x_label = tl.load(
                XLABEL + rows, mask=valid, other=0.0, cache_modifier=".cg"
            )
            label_logprob = (x_label.to(tl.float32) - rmx) - log_sum
            tl.store(MAX + rows, rmx, mask=valid)
            tl.store(LOG_SUM + rows, log_sum, mask=valid)
            tl.store(
                TERM + rows,
                tl.where(labels == IGNORE_INDEX, 0.0, label_logprob),
                mask=valid,
            )
        tl.debug_barrier()
        _nll_sum(TERM, LOSS, T, NLL_THREADS, NLL_LOG2)


@triton.jit
def _backward_kernel(
    X,
    LABELS,
    MAX,
    LOG_SUM,
    GRAD,
    GRAD_X,
    V,
    IGNORE_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    x = tl.load(X + row * V + offs, mask=mask, other=0.0).to(tl.float32)
    mx = tl.load(MAX + row)
    log_sum = tl.load(LOG_SUM + row)
    label = tl.load(LABELS + row)
    neg_grad = -tl.load(GRAD)
    labeled = label != IGNORE_INDEX
    row_sum = tl.where(labeled, neg_grad, 0.0)
    grad_label = tl.where(labeled & (offs == label), neg_grad, 0.0)
    prob = libdevice.exp((x - mx) - log_sum)
    grad_x = tl.fma(-prob, row_sum, grad_label)
    tl.store(GRAD_X + row * V + offs, grad_x.to(GRAD_X.dtype.element_ty), mask=mask)


class _Pointer:
    """A kernel pointer argument at a raw address (Triton takes any object with
    ``data_ptr()`` and ``dtype``)."""

    def __init__(self, address, dtype):
        self._address = address
        self.dtype = dtype

    def data_ptr(self):
        return self._address


def covers(pred_TV, labels_T) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 or fp32 pred
    [T, V] with T >= 1 and V >= MIN_VOCAB, and contiguous int64 labels [T]."""
    return (
        pred_TV.dtype in (torch.bfloat16, torch.float32)
        and pred_TV.dim() == 2
        and labels_T.shape == (pred_TV.shape[0],)
        and labels_T.dtype == torch.int64
        and pred_TV.shape[0] >= 1
        and pred_TV.shape[1] >= MIN_VOCAB
        and pred_TV.is_contiguous()
        and labels_T.is_contiguous()
    )


# Launch shape only, tuned on GB300: the split kernel's programs per row,
# the most of them on an SM at once, and its loads in flight per loop (the
# software pipeline's depth).
_SPLIT_G = 8
_SPLIT_PER_SM = 8
_SPLIT_STAGES = 16
# Launch shapes only, tuned on GB300: the small kernel takes up to
# _SMALL_MAX_ROWS aligned bf16 rows, with the first of these (programs per
# row G, threads per lane H, chunks kept in registers: all, or at most KR)
# whose grid fits on the GPU at once.
_SMALL_MAX_ROWS = 64
_SMALL_SHAPES = ((8, 2, None), (8, 1, None), (8, 1, 40), (8, 1, 32), (8, 1, 24))
_SMALL_UNROLL = 4
# The forward kernels sum the loss themselves up to this many rows (tuned on
# GB300). Past it nll_loss runs (the same sum): each row's program then
# retires without the atomic that counts the rows, which costs more over
# many waves of programs than nll_loss's kernel.
_SUM_LOSS_MAX_ROWS = 1024


@functools.cache
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _nll_threads(num_tokens):
    """nll_loss's block for ``num_tokens`` rows (Loss.cu's nll_loss_threads:
    2 ^ round(log2(T / 16)) threads, T / 16 rounded down, clamped to
    [32, 1024]; T < 16 gives 32)."""
    rows = num_tokens // 16
    if rows == 0:
        return 32
    return min(max(1 << math.floor(math.log2(rows) + 0.5), 32), 1024)


def _use_split(dtype, num_tokens, num_sms):
    """Whether the split kernel runs: for few rows, which leave most SMs idle
    with a program per row. Tuned on GB300. (On many fp32 rows it takes
    0.87x to 0.93x a program per row's time at 1k to 64k tokens from a cold
    L2, but 1.16x to 1.28x right after bf16 GEMMs, as in a training step.)"""
    if dtype == torch.float32:
        return 3 * num_tokens < num_sms
    return 4 * num_tokens < num_sms


_PROGRAMS_PER_SM = {}


def _programs_per_sm(kernel, key, args, kwargs):
    """How many programs of a cooperative kernel the driver fits on an SM at
    once (registers, shared memory, threads): a cooperative launch takes at
    most that many times the SMs."""
    # The compiled kernel also depends on what Triton specializes the
    # arguments on: 16-byte alignment, and integers equal to 1.
    key = (kernel.fn.__name__, key) + tuple(
        (a % 16 == 0, a == 1) if isinstance(a, int) else a.data_ptr() % 16 == 0
        for a in args
    )
    if key not in _PROGRAMS_PER_SM:
        compiled = kernel.warmup(*args, grid=(1,), **kwargs)
        compiled.run  # loads the binary
        err, num = cuda_driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            cuda_driver.CUfunction(compiled.function),
            32 * compiled.metadata.num_warps,
            compiled.metadata.shared,
        )
        if err != cuda_driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor: {err}")
        _PROGRAMS_PER_SM[key] = num
    return _PROGRAMS_PER_SM[key]


# The kernels' assert options: the label assert, as Inductor compiles its
# indirect-indexing asserts.
_ASSERT_OPTIONS = dict(debug=True, sanitize_overflow=False, **_OPTIONS)


@functools.cache
def _placeholder(device, dtype):
    """A 16-byte-aligned tensor in place of one of the small kernel's
    buffers, to compile it for the occupancy query (Triton specializes on
    the dtypes and alignments)."""
    return torch.empty(8, device=device, dtype=dtype)


def _small_forward(pred_TV, labels_T, ignore_index, max_T, log_sum_T, loss):
    """Launch the small kernel with the first of _SMALL_SHAPES whose grid fits
    on the GPU at once; False (nothing launched) if none does."""
    num_tokens, vocab_size = pred_TV.shape
    device = pred_TV.device
    num_chunks = vocab_size // 4096
    nll_threads = _nll_threads(num_tokens)
    tried = set()
    for g, h, kr in _SMALL_SHAPES:
        kr = num_chunks if kr is None else min(kr, num_chunks)
        if (g, h, kr) in tried or (h > 1 and kr < num_chunks):
            continue
        tried.add((g, h, kr))
        kwargs = dict(
            IGNORE_INDEX=ignore_index,
            G=g,
            H=h,
            NM=num_chunks,
            KR=kr,
            NTAIL=triton.cdiv(vocab_size % 4096, 1024),
            UNROLL=_SMALL_UNROLL,
            NLL_THREADS=nll_threads,
            NLL_LOG2=nll_threads.bit_length() - 1,
            num_warps=32 // g * h,
            # A row's programs wait on each other: the driver starts the
            # whole grid at once, also while other kernels hold SMs.
            launch_cooperative_grid=True,
            **_ASSERT_OPTIONS,
        )
        f32, i64 = (_placeholder(device, d) for d in (torch.float32, torch.int64))
        xlabel = _placeholder(device, pred_TV.dtype)
        args = (pred_TV, labels_T, f32, f32, f32, f32, i64, xlabel, f32, i64)
        args += (num_tokens, vocab_size)
        key = (device, vocab_size, ignore_index, g, h, kr, nll_threads)
        per_sm = _programs_per_sm(_small_forward_kernel, key, args, kwargs)
        if per_sm * _num_sms(device) < num_tokens * g:
            continue
        # The program count, then each program's max slot (16-byte aligned).
        sync = torch.zeros(2 + num_tokens * g, device=device, dtype=torch.int64)
        _small_forward_kernel[(num_tokens * g,)](
            pred_TV,
            labels_T,
            max_T,
            log_sum_T,
            torch.empty(num_tokens, device=device, dtype=torch.float32),  # terms
            loss,
            sync[2:],
            torch.empty(num_tokens, device=device, dtype=pred_TV.dtype),
            torch.empty(num_tokens * 32, device=device, dtype=torch.float32),
            sync,
            num_tokens,
            vocab_size,
            **kwargs,
        )
        return True
    return False


def forward(pred_TV, labels_T, *, ignore_index: int):
    """``(loss, max_T, log_sum_T)``: the summed loss, then each row's max and
    ``log(sum(exp(x - max)))``, which ``backward`` takes."""
    num_tokens, vocab_size = pred_TV.shape
    device = pred_TV.device
    f32 = dict(device=device, dtype=torch.float32)
    max_T = torch.empty(num_tokens, **f32)
    log_sum_T = torch.empty(num_tokens, **f32)
    loss = torch.empty((), **f32)
    # Native reduces fp32 logits: these themselves (a chunk view may start
    # mid-vector), or a fresh, aligned upcast of bf16 ones.
    if pred_TV.dtype == torch.float32:
        base_shift = pred_TV.data_ptr() % 16 // 4
    else:
        base_shift = 0
    aligned_base = _Pointer(
        pred_TV.data_ptr() - base_shift * pred_TV.element_size(), pred_TV.dtype
    )
    aligned = vocab_size % 4 == 0 and base_shift == 0
    if (
        aligned
        and pred_TV.dtype == torch.bfloat16
        and num_tokens <= _SMALL_MAX_ROWS
        and _small_forward(pred_TV, labels_T, ignore_index, max_T, log_sum_T, loss)
    ):
        return loss, max_T, log_sum_T
    # nll_loss's terms: each row's label log-prob, +0 on ignored rows.
    term_T = torch.empty(num_tokens, **f32)
    sum_loss = num_tokens <= _SUM_LOSS_MAX_ROWS
    nll_threads = _nll_threads(num_tokens) if sum_loss else 32
    nll = dict(
        # bf16 logits load as int32 pairs where they are 4-byte aligned (the
        # rows' vectors then are too).
        WORDS=pred_TV.dtype == torch.bfloat16 and pred_TV.data_ptr() % 4 == 0,
        SUM_LOSS=sum_loss,
        NLL_THREADS=nll_threads,
        NLL_LOG2=nll_threads.bit_length() - 1,
    )
    num_sms = _num_sms(device)
    if _use_split(pred_TV.dtype, num_tokens, num_sms):
        stages = _SPLIT_STAGES
        args = (
            pred_TV,
            aligned_base,
            labels_T,
            max_T,
            log_sum_T,
            term_T,
            loss,
            torch.empty(num_tokens * _SPLIT_G, **f32),  # each program's max
            torch.empty(num_tokens * 32, **f32),  # warp sums
            # Programs past the max and past the sum, per row; rows done.
            torch.zeros(2 * num_tokens + 1, device=device, dtype=torch.int32),
            num_tokens,
            vocab_size,
            base_shift,
        )
        kwargs = dict(
            IGNORE_INDEX=ignore_index,
            ALIGNED=aligned,
            G=_SPLIT_G,
            NUM_STAGES=stages,
            num_warps=32 // _SPLIT_G,
            # A row's programs wait on each other: the driver starts the
            # whole grid at once (it fits, see _programs_per_sm), also while
            # other kernels (collectives on other streams) hold SMs.
            launch_cooperative_grid=True,
            **nll,
            **_ASSERT_OPTIONS,
        )
        key = (device, pred_TV.dtype, aligned, ignore_index, stages, nll_threads)
        per_sm = min(
            _SPLIT_PER_SM, _programs_per_sm(_split_forward_kernel, key, args, kwargs)
        )
        groups = min(num_tokens, num_sms * per_sm // _SPLIT_G)
        _split_forward_kernel[(groups * _SPLIT_G,)](*args, **kwargs)
    else:
        # Launch shape only (loop unrolling of the max and sum passes): tuned
        # on GB300.
        unroll_max, unroll_sum = 4, 4
        if pred_TV.dtype == torch.float32 and num_tokens > 2 * num_sms:
            unroll_sum = 2
        # fp32 rows (800 KB at 200k logits), a program per SM, don't all stay
        # in L2 between the max and sum passes: the max pass reads each row's
        # chunks last to first, software-pipelined, so the sum pass finds its
        # first chunks still there (0.88-0.96x the time from 256 rows). Not
        # up to 1.5 rows per SM (they mostly fit; 1.0-1.05x there) or for
        # bf16 rows (they stay, and it slows them).
        fp32_rows = pred_TV.dtype == torch.float32 and 2 * num_tokens > 3 * num_sms
        max_stages = 4 if fp32_rows else 0
        _forward_kernel[(num_tokens,)](
            pred_TV,
            aligned_base,
            labels_T,
            max_T,
            log_sum_T,
            term_T,
            loss,
            torch.zeros(1, device=device, dtype=torch.int32),  # rows done
            num_tokens,
            vocab_size,
            base_shift,
            IGNORE_INDEX=ignore_index,
            ALIGNED=aligned,
            UNROLL_MAX=unroll_max,
            UNROLL_SUM=unroll_sum,
            MAX_STAGES=max_stages,
            num_warps=32,
            **nll,
            **_ASSERT_OPTIONS,
        )
    if not sum_loss:
        # nll_loss sums the terms in the same order; every row's target is 0
        # (an ignored row's term is +0, which subtracts exactly).
        loss = torch.nn.functional.nll_loss(
            term_T[:, None],
            torch.zeros(num_tokens, device=device, dtype=torch.int64),
            reduction="sum",
        )
    return loss, max_T, log_sum_T


def backward(grad, pred_TV, labels_T, max_T, log_sum_T, *, ignore_index: int):
    """``pred_TV``'s gradient for the loss's gradient ``grad``."""
    num_tokens, vocab_size = pred_TV.shape
    grad_TV = torch.empty_like(pred_TV)
    # Launch shape only: tuned on GB300.
    block = 4096 if pred_TV.dtype == torch.bfloat16 else 2048
    _backward_kernel[(num_tokens, triton.cdiv(vocab_size, block))](
        pred_TV,
        labels_T,
        max_T,
        log_sum_T,
        grad.contiguous(),
        grad_TV,
        vocab_size,
        IGNORE_INDEX=ignore_index,
        BLOCK=block,
        num_warps=4,
        **_OPTIONS,
    )
    return grad_TV
