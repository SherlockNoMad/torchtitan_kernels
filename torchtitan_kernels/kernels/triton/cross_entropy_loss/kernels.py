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
    nll_loss asserts, and nll_loss's target (0, or the ignore index).
  - The loss is nll_loss on those log-probs, the same ATen call, so it sums
    over tokens in native's order at every T.
- Backward, elementwise: ``fma(-exp((x - max) - log(sum)), s, g_label)``
  with ``s = -g`` on a labeled row (0 on an ignored one) and ``g_label = -g``
  at the label (0 elsewhere), as native's log_softmax backward rounds it
  (its multiply and subtraction contracted to one fma).

Two forward kernels compute the same values, the lanes' sums in the same
order:

- ``_forward_kernel``, a program of 1024 lanes per row: many bf16 rows.
  It reads each row twice: the max pass loads it with L2's evict_last
  priority and the sum pass with evict_first, so the sum pass finds the row
  in L2 while the rows in flight fit there (two programs per SM: bf16 rows
  do, fp32 rows of 200k logits don't).
- ``_split_forward_kernel``, G = 8 programs per row, each holding 128 of
  native's lanes (lane t's vectors stay lane t's): fp32 rows, and few rows
  (where a program per row leaves most SMs idle). Its grid is persistent
  (as many programs as fit on the SMs at once, at most 8 per SM), so it has
  half the rows in flight of a program per row, and the sum pass finds more
  of them in L2. Each program publishes its lanes' max and waits for its
  group's G (a counter per row), takes their max, sums its lanes, and
  stores its 4 warp sums; the group's last program (a second counter) adds
  the row's 32 warp sums with the same halving tree. Since a group's
  programs wait on each other, the kernel is a cooperative launch
  (``launch_cooperative_grid``): the driver starts the whole grid at once,
  also while other kernels (collectives on other streams) hold SMs, and the
  grid is sized to the driver's limit for it (its occupancy per SM times
  the SMs). Loads are software-pipelined (``tl.range(num_stages=...)``).

Kernels are compiled without fp contraction (``enable_fp_fusion=False``,
native's contractions are explicit ``tl.fma``) and without flushing
denormals (``enable_reflect_ftz=False``).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300
(sm_103, 152 SMs), Triton 3.9.0. Native's order is a property of torch's
kernels and the compiler they are built with; other torch builds or GPUs can
change it.
"""

import functools

import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cuda_driver
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.softmax_order import add_vectors

# Native's log_softmax takes other kernels (another order) for shorter rows.
MIN_VOCAB = 16384

_FP32_LOWEST = tl.constexpr(-3.4028234663852886e38)
_NEG_INF = tl.constexpr(float("-inf"))
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)


@triton.jit
def _chunk_max(m, p):
    """``m`` after the 4096 elements at ``p``, compared in the logits' dtype
    (exact; the max ignores NaNs). evict_last keeps them in L2 for the sum."""
    x = tl.load(p + tl.arange(0, 4096), eviction_policy="evict_last")
    return tl.maximum(m, x)


@triton.jit
def _row_max(x_row, V, UNROLL: tl.constexpr):
    """The max of a 16-byte-aligned row: its whole 4096-element chunks, then
    the rest. Max takes any order."""
    offs = tl.arange(0, 4096)
    num_main = V - V % 4096
    m = tl.full([4096], _NEG_INF, x_row.dtype.element_ty)
    for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
        m = _chunk_max(m, x_row + c)
    x = tl.load(x_row + num_main + offs, mask=num_main + offs < V, other=_NEG_INF)
    mx = tl.maximum(tl.max(m, axis=0).to(tl.float32), tl.max(x.to(tl.float32), axis=0))
    return tl.maximum(mx, _FP32_LOWEST)


@triton.jit
def _row_max_unaligned(x_row, body, V, head, UNROLL: tl.constexpr):
    """The max of a row that starts mid-vector: its vectors from the first
    16-byte boundary (``body``, ``head`` elements in), then the < 4 elements
    before it and the < 4 after its last whole vector. Max takes any order."""
    offs = tl.arange(0, 4096)
    size = (V - head) // 4 * 4  # whole vectors from body
    num_main = size - size % 4096
    m = tl.full([4096], _NEG_INF, x_row.dtype.element_ty)
    for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
        m = _chunk_max(m, body + c)
    x = tl.load(body + num_main + offs, mask=num_main + offs < size, other=_NEG_INF)
    e = tl.arange(0, 8)
    idx = tl.where(e < 4, e, head + size + e - 4)
    edge = tl.load(x_row + idx, mask=tl.where(e < 4, e < head, idx < V), other=_NEG_INF)
    mx = tl.maximum(tl.max(m, axis=0).to(tl.float32), tl.max(x.to(tl.float32), axis=0))
    mx = tl.maximum(mx, tl.max(edge.to(tl.float32), axis=0))
    return tl.maximum(mx, _FP32_LOWEST)


@triton.jit
def _add_chunk(acc, p, mx, LANES: tl.constexpr):
    """``acc`` after each lane t's 4-vector (elements 4 t .. 4 t + 3, in
    order) of the 4 LANES elements at ``p``, their last read (evict_first).
    bf16 logits load as int32 pairs: element 2 w is word w's low half,
    2 w + 1 its high half, and a bf16's fp32 value is its bits shifted up 16
    (one instruction per element)."""
    if p.dtype.element_ty == tl.bfloat16:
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
        return add_vectors(acc, libdevice.exp(x - mx), LANES)


@triton.jit
def _row_sum_exp(
    x_row, body, V, mx, shift, ALIGNED: tl.constexpr, UNROLL: tl.constexpr
):
    """sum(exp(x - mx)) over a row in the 1024-lane order (32 warps). On a row
    that starts mid-vector, ``body`` points at the row's element ``start``
    (a 16-byte boundary), so the 4-vector loads stay vectorized."""
    offs1 = tl.arange(0, 1024)
    acc = tl.zeros([1024], tl.float32)
    if ALIGNED:  # every row starts 16-byte aligned: vectorized loads
        num_main = V - V % 4096
        for c in tl.range(0, num_main, 4096, loop_unroll_factor=UNROLL):
            acc = _add_chunk(acc, x_row + c, mx, 1024)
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
            acc = _add_chunk(acc, body + c, mx, 1024)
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
    LABEL_LOGPROB,
    TARGET,
    row,
    V,
    mx,
    log_sum,
    IGNORE_INDEX: tl.constexpr,
    STORE_TARGET: tl.constexpr,
):
    """Store the row's max, ``log(sum)``, its label's log-prob and (if
    STORE_TARGET) nll_loss's target (0, or the ignore index), after a device
    assert that the label is in [0, V) or the ignore index, as native's
    nll_loss asserts."""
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
    tl.store(LABEL_LOGPROB + row, label_logprob)
    if STORE_TARGET:
        tl.store(TARGET + row, tl.where(ignored, IGNORE_INDEX, 0).to(tl.int64))


@triton.jit
def _forward_kernel(
    X,
    X_ALIGNED,
    LABELS,
    MAX,
    LOG_SUM,
    LABEL_LOGPROB,
    TARGET,
    V,
    base_shift,
    IGNORE_INDEX: tl.constexpr,
    ALIGNED: tl.constexpr,
    UNROLL_MAX: tl.constexpr,
    UNROLL_SUM: tl.constexpr,
    STORE_TARGET: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * V
    shift = ((base_shift + row * V) % 4).to(tl.int32)
    if ALIGNED:
        mx = _row_max(x_row, V, UNROLL_MAX)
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
        )
        start = tl.where(shift > 0, 1024 - shift, 0)
        body = X_ALIGNED + tl.multiple_of(base_shift + row * V + start, 4)
    log_sum = libdevice.log(
        _row_sum_exp(x_row, body, V, mx, shift, ALIGNED, UNROLL_SUM)
    )
    _finish_row(
        x_row,
        LABELS,
        MAX,
        LOG_SUM,
        LABEL_LOGPROB,
        TARGET,
        row,
        V,
        mx,
        log_sum,
        IGNORE_INDEX,
        STORE_TARGET,
    )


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
    LABEL_LOGPROB,
    TARGET,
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
            acc = _add_chunk(acc, body + c + 4 * l0, mx, L)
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
                LABEL_LOGPROB,
                TARGET,
                row,
                V,
                mx,
                libdevice.log(total),
                IGNORE_INDEX,
                True,
            )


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
# software pipeline's depth) at few and at many rows per program.
_SPLIT_G = 8
_SPLIT_PER_SM = 8
_SPLIT_STAGES = (16, 8)
_TARGET_MAX_ROWS = 8192


@functools.cache
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


_PROGRAMS_PER_SM = {}


def _use_split(dtype, num_tokens, num_sms):
    """Whether the split kernel runs: for few rows, which leave most SMs idle
    with a program per row, and for more fp32 rows than fit on the GPU at
    once, whose second read misses L2 with a program per row (two programs
    per SM, 0.8 MB each at V = 200k). Tuned on GB300."""
    if dtype == torch.float32:
        return 3 * num_tokens < num_sms or num_tokens > 2 * num_sms
    return 4 * num_tokens < num_sms


def _programs_per_sm(key, args, kwargs):
    """How many programs of the split kernel the driver fits on an SM at once
    (registers, shared memory, threads): a cooperative launch takes at most
    that many times the SMs."""
    # The compiled kernel also depends on what Triton specializes the
    # arguments on: 16-byte alignment, and integers equal to 1.
    key = (key,) + tuple(
        (a % 16 == 0, a == 1) if isinstance(a, int) else a.data_ptr() % 16 == 0
        for a in args
    )
    if key not in _PROGRAMS_PER_SM:
        compiled = _split_forward_kernel.warmup(*args, grid=(1,), **kwargs)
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


def forward(pred_TV, labels_T, *, ignore_index: int):
    """``(loss, max_T, log_sum_T)``: the summed loss, then each row's max and
    ``log(sum(exp(x - max)))``, which ``backward`` takes."""
    num_tokens, vocab_size = pred_TV.shape
    device = pred_TV.device
    f32 = dict(device=device, dtype=torch.float32)
    max_T = torch.empty(num_tokens, **f32)
    log_sum_T = torch.empty(num_tokens, **f32)
    label_logprob_T = torch.empty(num_tokens, **f32)
    target_T = torch.empty(num_tokens, device=device, dtype=torch.int64)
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
    num_sms = _num_sms(device)
    if _use_split(pred_TV.dtype, num_tokens, num_sms):
        stages = _SPLIT_STAGES[num_tokens * _SPLIT_G > num_sms * _SPLIT_PER_SM]
        args = (
            pred_TV,
            aligned_base,
            labels_T,
            max_T,
            log_sum_T,
            label_logprob_T,
            target_T,
            torch.empty(num_tokens * _SPLIT_G, **f32),  # each program's max
            torch.empty(num_tokens * 32, **f32),  # warp sums
            # Programs past the max and past the sum, per row.
            torch.zeros(2 * num_tokens, device=device, dtype=torch.int32),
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
            # The label assert, as Inductor compiles its indirect-indexing
            # asserts.
            debug=True,
            sanitize_overflow=False,
            **_OPTIONS,
        )
        key = (device, pred_TV.dtype, aligned, ignore_index, stages)
        per_sm = min(_SPLIT_PER_SM, _programs_per_sm(key, args, kwargs))
        groups = min(num_tokens, num_sms * per_sm // _SPLIT_G)
        _split_forward_kernel[(groups * _SPLIT_G,)](*args, **kwargs)
    else:
        # Launch shape only (loop unrolling of the max and sum passes): tuned
        # on GB300.
        unroll_max, unroll_sum = 4, 4
        # The kernel stores nll_loss's targets for up to _TARGET_MAX_ROWS rows
        # (two small kernels fewer); past that the store costs it more than
        # those kernels take.
        store_target = num_tokens <= _TARGET_MAX_ROWS
        _forward_kernel[(num_tokens,)](
            pred_TV,
            aligned_base,
            labels_T,
            max_T,
            log_sum_T,
            label_logprob_T,
            target_T,
            vocab_size,
            base_shift,
            IGNORE_INDEX=ignore_index,
            ALIGNED=aligned,
            UNROLL_MAX=unroll_max,
            UNROLL_SUM=unroll_sum,
            STORE_TARGET=store_target,
            num_warps=32,
            # The label assert, as Inductor compiles its indirect-indexing
            # asserts.
            debug=True,
            sanitize_overflow=False,
            **_OPTIONS,
        )
        if not store_target:
            target_T = torch.where(labels_T == ignore_index, ignore_index, 0)
    # nll_loss sums the labeled tokens' log-probs in native's order.
    loss = torch.nn.functional.nll_loss(
        label_logprob_T[:, None], target_T, reduction="sum", ignore_index=ignore_index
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
