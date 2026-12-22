# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for the per-rank local math of torchtitan's vocab-parallel
cross-entropy (``_LossParallelCrossEntropy``, used when TP > 1), bit for bit
with its eager ops on the validated environment below. The TP all-reduces
stay in torch, between the kernels.

Each rank holds bf16 or fp32 logits ``[T, V_local]``. The eager forward runs
about ten fp32 ops over that chunk (amax, the target mask, the upcast (a no-op
on fp32 logits), ``x - max``, ``exp``, a ``where`` and ATen's sum); its
backward about eight more. These kernels read the logits twice in the forward
and once in the backward:

- ``local_max``: per row, ``amax`` in the logits' dtype (exact;
  NaN-propagating, as ATen's max), upcast to fp32.
- ``local_target_and_sumexp`` (after the max all-reduce): the target's
  shifted logit ``x[t] - max`` (0 where the target is not on this rank or
  ignored), each row's target lane (-1 if none), and the non-target sum of
  ``exp(x - max)`` in the order of ATen's generic reduction (Reduce.cuh) over
  the fresh ``[T, V_local]`` fp32 tensor eager sums. For a row-contiguous
  fp32 tensor with V % 4 == 0, at least 16 rows and no split across CTAs
  (``row_sum_layout``), ATen's block is 32 x 16 threads, all on one row: lane
  ``l`` adds the 4-vectors ``l, l + 512, ...`` element-wise into 4
  accumulators from +0, chains them ``((a0 + a1) + a2) + a3``, then the 32
  lanes of each warp combine by a halving tree, then the 16 warps by another
  (``row_sum_order.lane_tree``). The target's element adds +0 (eager's
  ``where(is_target, 0, exp)``); the kernel masks it only in the chunk that
  holds it.
- ``backward``: elementwise, ``p = div.rn(exp(x - max), sum_exp)``, the
  target's slot gets ``target_grad``, times the masked ``grad_output``, plus
  ``p * grad_lse`` when the forward returned lse (two roundings, as eager's
  ``mul_`` then ``add_``), rounded once to the logits' dtype (none for
  fp32). ``div.rn`` is ptxas's own fast path (``r0 = rcp.approx(s)``,
  ``r1 = fma(r0, fma(-s, r0, 1), r0)``, ``q0 = fma(e, r1, 0)``,
  ``q = fma(r1, fma(-s, q0, e), q0)``) with ``r0`` and ``r1`` computed once
  per row, on ``e * 2**64`` (exact) instead of ``e``:

  - For ``1 <= s < 2**24`` and ``n`` in ``{0} U [2**-100, 2**64]`` every
    intermediate is normal and the residual exact, so the steps are a
    power-of-2 scaling of the same steps at ``n`` in ``[1, 2)``, where FCHK
    passes and they are ``div.rn``. ``e * 2**64`` is in that range for every
    ``e`` in [0, 1], so ``qs = div.rn(e * 2**64, s)``.
  - ``qs * 2**-64`` is then the quotient while it is normal. Where it is
    denormal it rounds a second time, which differs from ``div.rn``'s one
    rounding only when ``qs`` falls exactly halfway between two denormals
    (often: in the top denormal binade, ``qs`` has one bit past the grid).
    There the exact residual ``fma(-s, qs, e * 2**64)`` gives the side the
    true quotient lies on, and the kernel rounds to it (ties, a zero
    residual, keep the product's ties-to-even). Every element runs this
    check (about 5 instructions): branching on it per block or per row cost
    more than it saved.
  - A row whose ``s`` is outside ``[1, 2**24)`` (NaN: the row has a NaN, an
    infinity or only -inf) runs ``div.rn`` itself.

``exp`` is libdevice's ``expf`` (eager's ``std::exp``). Kernels are compiled
without fp contraction (``enable_fp_fusion=False``) and without flushing
denormals (``enable_reflect_ftz=False``), and index with int64.

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. ATen's reduction order belongs to that torch build
and GPU; other builds or GPUs can change it.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from torchtitan_kernels.kernels.triton.row_sum_order import lane_tree

IGNORE_INDEX = -100
# ATen's row-sum order is modeled from this many rows up.
MIN_ROWS = 16

_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
_NEG_INF = tl.constexpr(float("-inf"))
_D_MAX = tl.constexpr(2.0**24)  # the division fast path's bound on the row's sum
# e is scaled by 2**64 into the fast path's range [2**-100, 2**64]. The
# denormal grid (2**-149) is 2**-85 there; half of it is 2**-86.
_SCALE = tl.constexpr(2.0**64)
_UNSCALE = tl.constexpr(2.0**-64)
_HALF_GRID = tl.constexpr(2.0**-86)


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_sum_layout(rows: int, row_len: int, device) -> tuple[int, int] | None:
    """``(lanes, warps)`` of ATen's sum over the last dim of a contiguous fp32
    ``[rows, row_len]`` tensor (setReduceConfig), or None where these kernels
    don't model it: row_len % 4 != 0 (rows not all 16-byte aligned), fewer
    than ``MIN_ROWS`` rows, one warp per row, or a row split across CTAs.

    ATen splits a tensor of 2**31 bytes or more into 32-bit-indexable pieces
    along the rows; each piece picks its own layout from its row count, which
    only matters below 512 rows."""
    if row_len % 4 != 0 or row_len // 4 <= 128 or rows < MIN_ROWS:
        return None
    piece_rows = rows
    while piece_rows * row_len * 4 >= 2**31:
        piece_rows //= 2
    dim0, dim1 = row_len // 4, piece_rows
    d0 = _last_pow2(dim0) if dim0 < 512 else 512
    d1 = _last_pow2(dim1) if dim1 < 512 else 512
    width = min(d0, 32)
    height = min(d1, 512 // width)
    width = min(d0, 512 // height)
    values_per_thread = -(-row_len // width)
    if width != 32 or not (
        values_per_thread >= height * 16 or values_per_thread >= 256
    ):
        return None
    values_per_thread = -(-row_len // (width * height))
    props = torch.cuda.get_device_properties(device)
    target = props.multi_processor_count * (
        props.max_threads_per_multi_processor // (width * height)
    )
    if values_per_thread >= 256 and piece_rows <= target:
        ctas = max(
            min(-(-target // piece_rows), -(-values_per_thread // 16)),
            -(-values_per_thread // 256),
        )
        if ctas > 1:
            return None
    return width * height, height


def covers(logits_TV: torch.Tensor, labels_T: torch.Tensor) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 or fp32
    ``[T, V_local]`` logits whose eager row sum ``row_sum_layout`` models, and
    contiguous int64 labels ``[T]``."""
    return (
        logits_TV.dtype in (torch.bfloat16, torch.float32)
        and logits_TV.dim() == 2
        and logits_TV.is_contiguous()
        and labels_T.shape == (logits_TV.shape[0],)
        and labels_T.dtype == torch.int64
        and labels_T.is_contiguous()
        and row_sum_layout(*logits_TV.shape, logits_TV.device) is not None
    )


# --------------------------------------------------------------------------
# local_max
# --------------------------------------------------------------------------
@triton.jit
def _max_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _amax_kernel(X, OUT, V, BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * V
    offs = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], _NEG_INF, X.dtype.element_ty)
    num_main = V - V % BLOCK
    for c in tl.range(0, num_main, BLOCK, loop_unroll_factor=UNROLL):
        m = _max_nan(m, tl.load(x_row + c + offs))
    x = tl.load(x_row + num_main + offs, mask=num_main + offs < V, other=_NEG_INF)
    m = _max_nan(m, x)
    tl.store(OUT + row, tl.reduce(m.to(tl.float32), 0, _max_nan))


def local_max(logits_TV: torch.Tensor) -> torch.Tensor:
    """``torch.amax(logits_TV, -1, keepdim=True).float()``, ``[T, 1]``."""
    num_tokens, vocab_size = logits_TV.shape
    max_T1 = torch.empty(num_tokens, 1, device=logits_TV.device, dtype=torch.float32)
    # Launch shape only: tuned on GB300.
    _amax_kernel[(num_tokens,)](
        logits_TV, max_T1, vocab_size, BLOCK=4096, UNROLL=4, num_warps=8, **_OPTIONS
    )
    return max_T1


# --------------------------------------------------------------------------
# local_target_and_sumexp
# --------------------------------------------------------------------------
@triton.jit
def _bf16_pair(w):
    """int32 words holding two bf16 each -> their fp32 values (low, high)."""
    lo = (w << 16).to(tl.float32, bitcast=True)
    hi = (w & -65536).to(tl.float32, bitcast=True)
    return lo, hi


@triton.jit
def _load_vectors(p, rem, LOAD_MASK: tl.constexpr, LANES: tl.constexpr):
    """Each lane l's 4-vector (elements 4 l .. 4 l + 3, as fp32) of the
    ``4 * LANES`` logits at ``p``; past ``rem`` 0 when ``LOAD_MASK``. bf16
    logits load as int32 pairs (a bf16's fp32 value is its bits shifted up
    16)."""
    if p.dtype.element_ty == tl.bfloat16:
        offs = tl.arange(0, 2 * LANES)
        words = p.to(tl.pointer_type(tl.int32)) + offs
        if LOAD_MASK:
            w = tl.load(words, mask=offs * 2 < rem, other=0)
        else:
            w = tl.load(words, eviction_policy="evict_first")
        w0, w1 = tl.split(tl.reshape(w, [LANES, 2]))
        a0, a1 = _bf16_pair(w0)
        a2, a3 = _bf16_pair(w1)
    else:
        offs = tl.arange(0, 4 * LANES)
        if LOAD_MASK:
            v = tl.load(p + offs, mask=offs < rem, other=0.0)
        else:
            v = tl.load(p + offs, eviction_policy="evict_first")
        v_even, v_odd = tl.split(tl.reshape(v, [LANES, 2, 2]))  # 4 l + {0, 2}, + {1, 3}
        a0, a2 = tl.split(v_even)
        a1, a3 = tl.split(v_odd)
    return a0, a1, a2, a3


@triton.jit
def _add_chunk(
    acc0,
    acc1,
    acc2,
    acc3,
    p,
    mx,
    l4,
    t,
    rem,
    MASK: tl.constexpr,
    LOAD_MASK: tl.constexpr,
    LANES: tl.constexpr,
):
    """Each lane's 4 accumulators after its next 4-vector of the logits at
    ``p``: ``exp(x - mx)``, +0 at column ``t`` and from ``rem`` on when
    ``MASK``."""
    a0, a1, a2, a3 = _load_vectors(p, rem, LOAD_MASK, LANES)
    e0 = libdevice.exp(a0 - mx)
    e1 = libdevice.exp(a1 - mx)
    e2 = libdevice.exp(a2 - mx)
    e3 = libdevice.exp(a3 - mx)
    if MASK:
        e0 = tl.where((l4 == t) | (l4 >= rem), 0.0, e0)
        e1 = tl.where((l4 + 1 == t) | (l4 + 1 >= rem), 0.0, e1)
        e2 = tl.where((l4 + 2 == t) | (l4 + 2 >= rem), 0.0, e2)
        e3 = tl.where((l4 + 3 == t) | (l4 + 3 >= rem), 0.0, e3)
    return acc0 + e0, acc1 + e1, acc2 + e2, acc3 + e3


@triton.jit
def _target_sumexp_kernel(
    X,
    LABELS,
    MAX,
    TARGET_SHIFTED,
    NON_TARGET_SUMEXP,
    TARGET_LANE,
    V,
    vocab_start,
    IGNORE_INDEX: tl.constexpr,
    LANES: tl.constexpr,
    WARPS: tl.constexpr,
    UNROLL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * V
    mx = tl.load(MAX + row)
    label = tl.load(LABELS + row)
    ignored = label == IGNORE_INDEX
    safe = tl.where(ignored, 0, label)
    out_of_range = ignored | (safe < vocab_start) | (safe >= vocab_start + V)
    local = tl.where(out_of_range, 0, safe - vocab_start)
    lane = tl.where(out_of_range, -1, local)
    x_target = tl.load(x_row + local).to(tl.float32)
    tl.store(TARGET_SHIFTED + row, tl.where(out_of_range, 0.0, x_target - mx))
    tl.store(TARGET_LANE + row, lane)

    CH: tl.constexpr = 4 * LANES
    l4 = tl.arange(0, LANES) * 4
    acc0 = tl.zeros([LANES], tl.float32)
    acc1 = tl.zeros([LANES], tl.float32)
    acc2 = tl.zeros([LANES], tl.float32)
    acc3 = tl.zeros([LANES], tl.float32)
    num_main = V - V % CH
    lane32 = lane.to(tl.int32)
    # The whole chunk that holds the target, else num_main (none).
    tchunk = tl.where((lane32 >= 0) & (lane32 < num_main), lane32 // CH * CH, num_main)
    for c in tl.range(0, tchunk, CH, loop_unroll_factor=UNROLL):
        acc0, acc1, acc2, acc3 = _add_chunk(
            acc0, acc1, acc2, acc3, x_row + c, mx, l4, 0, CH, False, False, LANES
        )
    if tchunk < num_main:
        c = tchunk
        acc0, acc1, acc2, acc3 = _add_chunk(
            acc0,
            acc1,
            acc2,
            acc3,
            x_row + c,
            mx,
            l4,
            lane32 - c,
            CH,
            True,
            False,
            LANES,
        )
    # Start <= end: an unrolled loop over an empty range with start > end runs
    # its remainder once (Triton 3.9.0).
    for c in tl.range(
        tl.minimum(tchunk + CH, num_main), num_main, CH, loop_unroll_factor=UNROLL
    ):
        acc0, acc1, acc2, acc3 = _add_chunk(
            acc0, acc1, acc2, acc3, x_row + c, mx, l4, 0, CH, False, False, LANES
        )
    if num_main < V:
        c = num_main
        acc0, acc1, acc2, acc3 = _add_chunk(
            acc0,
            acc1,
            acc2,
            acc3,
            x_row + c,
            mx,
            l4,
            lane32 - c,
            V - c,
            True,
            True,
            LANES,
        )
    s = ((acc0 + acc1) + acc2) + acc3  # each lane's accumulators, in order
    total = lane_tree(tl.reshape(s, [1, LANES]), 1, LANES, WARPS)
    tl.store(NON_TARGET_SUMEXP + row + tl.arange(0, 1), total)


def local_target_and_sumexp(
    logits_TV: torch.Tensor,
    labels_T: torch.Tensor,
    max_T1: torch.Tensor,
    vocab_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(target_shifted_T1, non_target_sumexp_T1, target_lane_T)``: this
    rank's partials before their SUM all-reduces, and the target lanes the
    backward reads. ``max_T1`` is the all-reduced max."""
    num_tokens, vocab_size = logits_TV.shape
    layout = row_sum_layout(num_tokens, vocab_size, logits_TV.device)
    if layout is None or not covers(logits_TV, labels_T):
        raise ValueError(
            "vocab_parallel_cross_entropy takes contiguous bf16 or fp32 [T, V_local] logits with "
            f"T >= {MIN_ROWS}, V_local % 4 == 0 and no CTA split, and int64 labels [T]"
        )
    lanes, warps = layout
    f32 = {"device": logits_TV.device, "dtype": torch.float32}
    target_shifted_T1 = torch.empty(num_tokens, 1, **f32)
    non_target_sumexp_T1 = torch.empty(num_tokens, 1, **f32)
    target_lane_T = torch.empty(num_tokens, device=logits_TV.device, dtype=torch.int64)
    # Launch shape: the row order fixes 512 lanes (16 warps); UNROLL tuned on
    # GB300.
    _target_sumexp_kernel[(num_tokens,)](
        logits_TV,
        labels_T,
        max_T1,
        target_shifted_T1,
        non_target_sumexp_T1,
        target_lane_T,
        vocab_size,
        vocab_start,
        IGNORE_INDEX=IGNORE_INDEX,
        LANES=lanes,
        WARPS=warps,
        UNROLL=4,
        num_warps=warps,
        **_OPTIONS,
    )
    return target_shifted_T1, non_target_sumexp_T1, target_lane_T


# --------------------------------------------------------------------------
# backward
# --------------------------------------------------------------------------
@triton.jit
def _rcp_approx(d):
    """MUFU.RCP, the first step of ptxas's ``div.rn.f32`` fast path."""
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [d],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def div_by_row_sum(e, s):
    """``div.rn(e, s)`` for a block ``e`` in [0, 1] and its row's sum ``s``
    in [1, 2**24) (see the module docstring): ptxas's fast path on
    ``e * 2**64`` with ``r0``, ``r1`` once, unscaled, and the halfway
    denormal quotients rounded to the exact quotient's side."""
    s1 = tl.full([1], 0.0, tl.float32) + s
    r0 = _rcp_approx(s1)
    r1 = tl.fma(r0, tl.fma(-s1, r0, 1.0), r0)
    ns = e * _SCALE
    q0 = tl.fma(ns, r1, 0.0)
    qs = tl.fma(r1, tl.fma(-s1, q0, ns), q0)
    p = qs * _UNSCALE
    residual = tl.fma(-s1, qs, ns)
    halfway = (tl.abs(qs - p * _SCALE) == _HALF_GRID) & (residual != 0.0)
    side = tl.where(residual > 0.0, _HALF_GRID, -_HALF_GRID)
    return tl.where(halfway, (qs + side) * _UNSCALE, p)


@triton.jit
def _backward_kernel(
    X,
    LABELS,
    TARGET_LANE,
    MAX,
    SUM_EXP,
    TARGET_GRAD,
    GRAD,
    grad_stride,
    GRAD_LSE,
    grad_lse_stride,
    GRAD_X,
    V,
    IGNORE_INDEX: tl.constexpr,
    HAS_LSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * BLOCK
    cols = tl.arange(0, BLOCK)
    offs = start + cols
    mask = offs < V
    x = tl.load(X + row * V + offs, mask=mask, other=0.0).to(tl.float32)
    mx = tl.load(MAX + row)
    s = tl.load(SUM_EXP + row)
    target_grad = tl.load(TARGET_GRAD + row)
    lane_rel = (tl.load(TARGET_LANE + row) - start).to(tl.int32)
    labeled = tl.load(LABELS + row) != IGNORE_INDEX
    g_out = tl.where(labeled, tl.load(GRAD + row * grad_stride), 0.0)
    e = libdevice.exp(x - mx)
    if (s < 1.0) | (s >= _D_MAX) | (s != s):  # a NaN row
        p = tl.div_rn(e, s)
    else:
        p = div_by_row_sum(e, s)
    g = tl.where(cols == lane_rel, target_grad, p)
    g = g * g_out
    if HAS_LSE:
        g_lse = tl.where(labeled, tl.load(GRAD_LSE + row * grad_lse_stride), 0.0)
        g = g + p * g_lse
    tl.store(GRAD_X + row * V + offs, g.to(GRAD_X.dtype.element_ty), mask=mask)


def backward(
    logits_TV: torch.Tensor,
    labels_T: torch.Tensor,
    target_lane_T: torch.Tensor,
    max_T1: torch.Tensor,
    sum_exp_T1: torch.Tensor,
    target_grad_T1: torch.Tensor,
    grad_output: torch.Tensor,
    grad_lse_T: torch.Tensor | None,
    reduction: str,
) -> torch.Tensor:
    """The logits' gradient (``[T, V_local]``, the logits' dtype) from the forward's saved
    tensors, the loss's gradient (a scalar for ``reduction="sum"``, ``[T]``
    for ``"none"``) and lse's (``[T]``, or None without lse)."""
    num_tokens, vocab_size = logits_TV.shape
    grad_TV = torch.empty_like(logits_TV)
    if reduction == "none":
        grad, grad_stride = grad_output, grad_output.stride(0)
    else:
        grad, grad_stride = grad_output.reshape(1), 0
    has_lse = grad_lse_T is not None
    grad_lse, grad_lse_stride = (
        (grad_lse_T, grad_lse_T.stride(0)) if has_lse else (grad, 0)
    )
    # Launch shape only: tuned on GB300.
    block = 4096
    _backward_kernel[(num_tokens, triton.cdiv(vocab_size, block))](
        logits_TV,
        labels_T,
        target_lane_T,
        max_T1,
        sum_exp_T1,
        target_grad_T1,
        grad,
        grad_stride,
        grad_lse,
        grad_lse_stride,
        grad_TV,
        vocab_size,
        IGNORE_INDEX=IGNORE_INDEX,
        HAS_LSE=has_lse,
        BLOCK=block,
        num_warps=4,
        **_OPTIONS,
    )
    return grad_TV
