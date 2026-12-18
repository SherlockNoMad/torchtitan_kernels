# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``microbatch_load_balance_local_stats`` that match its
native reference bit for bit on the validated environment below.

Native (eager) runs ATen's CUDA kernels one at a time: the scores' L1 norm
per token (``linalg_vector_norm``, a reduction over the last dim),
``clamp_min(1e-12)``, the division, the padding mask's product, the sum over
tokens, and the routing map's cast to fp32 and its sum over tokens. In
backward, the division's and the mask product's gradients, the norm's
gradient (``sgn(x) * grad``) after ``clamp_min``'s, and the sum over the
experts of the division's gradient with respect to the norm. These kernels
do the forward in one pass over the tokens plus a small final sum, and the
backward in one pass, with every rounding native makes:

- Each token's sum over its E experts (the norm in forward, the norm's
  gradient in backward) adds in the order of ATen's reduction over the last
  dim of a contiguous ``[T, E]`` (``Reduce.cuh``): from E = 128 the row is
  read in 4-element vectors, else one element at a time; ``lanes`` threads
  take vectors (elements) ``x``, ``x + lanes``, ...; element i of a vector
  goes to the lane's accumulator i (without vectors, the lane's k-th element
  to accumulator ``k % 4``), each from +0; the lane adds them as
  ``((a0 + a1) + a2) + a3``, and the lanes combine by halving tree
  (``w[x] += w[x + offset]`` for offset = lanes / 2, ..., 1). ``lanes``
  follows from E and T (``row_order``): 32 at every model's E from 16 tokens,
  64 below. ``kernels/triton/row_sum_order.py`` models E >= 128 from 16
  tokens; these kernels add E = 64 and fewer tokens.
- Both sums over tokens add in the order of ATen's sum over dim 0 of a
  contiguous ``[T, E]`` fp32, from ``kernels/triton/column_sum_order.py``.
  The counts sum 0s and 1s, which no order changes below 2^24 tokens, but
  they take the same order.
- Divisions are IEEE (``tl.math.div_rn``: ``div.rn.f32``, subnormals kept;
  libdevice's ``div_rn`` is ``div.rn.ftz`` under Triton, which flushes
  them); ``clamp_min`` keeps NaN; the mask
  multiplies by 1.0 or 0.0, as the bool tensor's promotion does. A zero
  numerator takes the IEEE division's slow path, so padding columns read 1.0
  (masked out of every result), and the backward divides ``g`` before the
  mask's product: ``(g / d) * keep`` is native's ``(g * keep) / d`` bit for
  bit, signed zeros, NaN and inf included.
- Every sum starts from +0, as ATen's accumulators do, so a -0 term never
  reaches a sum's result (the backward adds each term to +0 first, then pairs
  them as ATen does).

Validated environment: torch 2.17.0.dev20261215+cu132, NVIDIA GB300 (sm_103,
152 SMs), Triton 3.9.0. The orders are those of ATen's reduction kernels on
CUDA; other torch builds or GPUs (the SM count sets the sums over tokens'
split) can change them.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine_partials,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.row_sum_order import lane_chain

EXPERTS = (64, 160, 256)  # every model's E (MODEL_DIMS)
EPS = 1e-12  # normalize's eps, which native's clamp_min takes as fp32
_MAX_THREADS = 512  # ATen's reduction block size limit
_FINAL_UNROLL = 16
_LAUNCH = dict(enable_fp_fusion=False)


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def row_order(num_experts: int, num_rows: int) -> tuple[int, int]:
    """``(vec, lanes)`` of ATen's fp32 sum over the last dim of a contiguous
    ``[num_rows, num_experts]`` (``setReduceConfig``): elements per vector
    load, and the threads that split a row. ``row_sum_order.config`` (32
    lanes of 4-value vectors at E >= 128 from 16 rows) plus the cases it
    leaves to native: E = 64, read one element at a time, and fewer than 16
    rows, where E = 256 takes 64 lanes."""
    vec = 4 if num_experts >= 128 else 1
    dim0 = num_experts // vec
    d0p = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    d1p = _last_pow2(num_rows) if num_rows < _MAX_THREADS else _MAX_THREADS
    lanes = min(d0p, 32)
    height = min(d1p, _MAX_THREADS // lanes)
    lanes = min(d0p, _MAX_THREADS // height)
    # Each lane then holds at most 2 vectors (elements), which _row_sum
    # covers; the warps never split a row at these widths.
    assert -(-dim0 // lanes) <= 2
    return vec, lanes


def covers(scores_TE, routing_map_TE, padding_mask_T) -> bool:
    """Whether these kernels take the inputs: contiguous fp32 scores ``[T,
    E]`` with T >= 1 and E one of the models' (64, 160, 256), starting 16
    bytes into their storage times k (native's vector loads shift at other
    offsets; storages start aligned), a contiguous bool routing map of the
    same shape, and a contiguous bool padding mask ``[T]`` or None."""
    return (
        scores_TE.dtype == torch.float32
        and scores_TE.dim() == 2
        and scores_TE.shape[0] >= 1
        and scores_TE.shape[1] in EXPERTS
        and scores_TE.is_contiguous()
        and scores_TE.storage_offset() % 4 == 0
        and routing_map_TE.dtype == torch.bool
        and routing_map_TE.shape == scores_TE.shape
        and routing_map_TE.is_contiguous()
        and (
            padding_mask_T is None
            or (
                padding_mask_T.dtype == torch.bool
                and tuple(padding_mask_T.shape) == (scores_TE.shape[0],)
                and padding_mask_T.is_contiguous()
            )
        )
    )


@triton.jit
def _halving_tree(w, BM: tl.constexpr, W: tl.constexpr):
    """``[BM, W]`` -> ``[BM]``: ``w[x] += w[x + o]`` for o = W / 2, .., 1
    (ATen's ``block_x_reduce`` on CUDA; W <= 64). At 64 lanes the warps
    combine first (``row_sum_order``'s ``lane_tree`` adds within each warp
    first, ATen's order where warps split a row, not lanes)."""
    if W >= 64:
        w = tl.sum(tl.reshape(w, [BM, 2, 32]), axis=1)
    if W >= 32:
        w = tl.sum(tl.reshape(w, [BM, 2, 16]), axis=1)
    if W >= 16:
        w = tl.sum(tl.reshape(w, [BM, 2, 8]), axis=1)
    if W >= 8:
        w = tl.sum(tl.reshape(w, [BM, 2, 4]), axis=1)
    if W >= 4:
        w = tl.sum(tl.reshape(w, [BM, 2, 2]), axis=1)
    if W >= 2:
        w = tl.sum(tl.reshape(w, [BM, 2, 1]), axis=1)
    return tl.reshape(w, [BM])


@triton.jit
def _row_sum(
    t,
    R: tl.constexpr,
    BM: tl.constexpr,
    C: tl.constexpr,
    VEC: tl.constexpr,
    W: tl.constexpr,
):
    """``[R, BM, C]`` -> ``[BM]``: each row's sum in ATen's order over the
    last dim (module docstring), for terms already added to +0. Row b's
    column ``r * C + c`` (zero-padded from E) is ``t[r, b, c]``: with vectors,
    R is the vectors per lane and C = 4 W (the layout keeps a lane's vectors
    in its registers), else R = 1."""
    if VEC == 4:
        # Vector r * W + x, element i is t[r, :, 4 x + i], into lane x's
        # accumulator i.
        if R == 2:
            acc = tl.sum(t, axis=0)
        else:
            acc = tl.reshape(t, [BM, C])
        lane = lane_chain(acc, BM, W, 4)
    else:
        # Element k * W + x is lane x's k-th, into accumulator k (k < 2).
        t2 = tl.reshape(t, [BM, C])
        if C == 2 * W:
            lane = tl.sum(tl.reshape(t2, [BM, 2, W]), axis=1)
        else:
            lane = t2
    return _halving_tree(lane, BM, W)


@triton.jit
def _clamp(norm, eps):
    # clamp_min(norm, eps), which passes NaN through
    return tl.where(norm != norm, norm, tl.maximum(norm, eps))


@triton.jit
def _split4(acc, R: tl.constexpr, BH: tl.constexpr, C: tl.constexpr):
    # [R, 4 * BH, C] (step i, warp y at row i * BH + y) -> four [BH, R * C]
    u = tl.permute(tl.reshape(acc, [R, 4, BH, C]), (2, 0, 3, 1))
    even, odd = tl.split(tl.reshape(u, [BH, R * C, 2, 2]))
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    return a0, a1, a2, a3


@triton.jit
def _forward_kernel(
    X,
    RMAP,
    MASK,
    NORM,
    PART,
    num_rows,
    stride,
    ctas_per_warp,
    eps,
    E: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    BH: tl.constexpr,
    VEC: tl.constexpr,
    W: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """CTA z of the sums over tokens (``column_sum_order``): its rows
    ``y + BH * z + (4 j + i) * stride``, 4 * BH per step, each token's norm
    (stored) and normalized scores, accumulated with the routing map's 0s
    and 1s; then each sum's CTA result. Grid ``(ctas,)``."""
    z = tl.program_id(0)
    col = tl.arange(0, R)[:, None, None] * C + tl.arange(0, C)[None, None, :]
    cmask = col < E
    i4 = tl.arange(0, 4)
    y = tl.arange(0, BH)
    first = tl.reshape(i4[:, None] * stride + (y[None, :] + BH * z), [4 * BH])
    acc_p = tl.zeros([R, 4 * BH, C], tl.float32)
    acc_c = tl.zeros([R, 4 * BH, C], tl.float32)
    for j in range(0, tl.cdiv(num_rows - BH * z, 4 * stride)):
        rows = first + j * 4 * stride
        rmask = rows < num_rows
        offs = rows.to(tl.int64)[None, :, None] * E + col
        m3 = rmask[None, :, None] & cmask
        # Padding reads 1, not 0: a zero numerator takes the division's slow
        # path.
        x = tl.load(X + offs, mask=m3, other=1.0)
        r = tl.load(RMAP + offs, mask=m3, other=0).to(tl.float32)
        norm = _row_sum(tl.where(m3, tl.abs(x), 0.0), R, 4 * BH, C, VEC, W)
        tl.store(NORM + rows, norm, mask=rmask)
        p = tl.math.div_rn(x, _clamp(norm, eps)[None, :, None])
        if HAS_MASK:
            pad = tl.load(MASK + rows, mask=rmask, other=1)
            p = p * tl.where(pad != 0, 0.0, 1.0)[None, :, None]
        acc_p += tl.where(m3, p, 0.0)
        acc_c += r
    cols = tl.arange(0, R * C)
    cmask2 = cols < E
    c0, c1, c2, c3 = _split4(acc_c, R, BH, C)
    store_partials(PART, c0, c1, c2, c3, z, cols, cmask2, E, ctas_per_warp, BH, R * C)
    p0, p1, p2, p3 = _split4(acc_p, R, BH, C)
    store_partials(
        PART + E * BH * ctas_per_warp,
        p0,
        p1,
        p2,
        p3,
        z,
        cols,
        cmask2,
        E,
        ctas_per_warp,
        BH,
        R * C,
    )


@triton.jit
def _final_kernel(
    PART,
    COUNTS,
    PROB_SUMS,
    ctas,
    ctas_per_warp,
    E: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    UNROLL: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    """``combine_partials`` of the counts (``program_id(1)`` 0) or the score
    sums (1) into their output, added onto it with ``ACCUMULATE``. Grid
    ``(cdiv(E, CB), 2)``."""
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < E
    which = tl.program_id(1)
    s = combine_partials(
        PART + which * E * BH * ctas_per_warp,
        ctas,
        ctas_per_warp,
        cols,
        cmask,
        BH,
        CB,
        UNROLL,
    )
    for k in tl.static_range(2):
        out = COUNTS if k == 0 else PROB_SUMS
        m = cmask & (which == k)
        if ACCUMULATE:
            s_k = tl.load(out + cols, mask=m, other=0.0) + s
        else:
            s_k = s
        tl.store(out + cols, s_k, mask=m)


@triton.jit
def _backward_kernel(
    X,
    MASK,
    NORM,
    G,
    GRAD_X,
    num_rows,
    eps,
    E: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    BM: tl.constexpr,
    VEC: tl.constexpr,
    W: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """``BM`` tokens' score gradients: the division's ``gp / d`` plus the
    norm's ``sgn(x) * gn``, with ``gn`` the token's sum of ``-gp * ((x / d) /
    d)`` where its norm passed ``clamp_min``. Grid ``(cdiv(T, BM),)``."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < num_rows
    col = tl.arange(0, R)[:, None, None] * C + tl.arange(0, C)[None, None, :]
    cmask = col < E
    m3 = rmask[None, :, None] & cmask
    offs = rows.to(tl.int64)[None, :, None] * E + col
    # Padding reads 1, not 0: a zero numerator takes the division's slow
    # path.
    x = tl.load(X + offs, mask=m3, other=1.0)
    norm = tl.load(NORM + rows, mask=rmask, other=1.0)
    # g at the tile's shape (the repeated loads hit L1): a [R, 1, C] load
    # takes a layout of its own, which the products would then follow.
    g = tl.load(G + (col + 0 * rows[None, :, None]), mask=m3, other=1.0)
    d = _clamp(norm, eps)[None, :, None]
    grad_self = tl.math.div_rn(g, d)
    if HAS_MASK:
        # Native's gp = g * mask, then gp / d. With mask 0 (a padding
        # token) that is ±0 / d = (g / d) * 0, with the same sign and NaN;
        # dividing g keeps zeros off the slow path.
        pad = tl.load(MASK + rows, mask=rmask, other=1)
        keep = tl.where(pad != 0, 0.0, 1.0)[None, :, None]
        gp = g * keep
        grad_self = grad_self * keep
    else:
        gp = g
    q = tl.math.div_rn(tl.math.div_rn(x, d), d)
    term = tl.where(m3, (-gp * q) + 0.0, 0.0)
    gn = tl.where(norm >= eps, _row_sum(term, R, BM, C, VEC, W), 0.0)
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    tl.store(GRAD_X + offs, grad_self + sign * gn[None, :, None], mask=m3)


def _tile(num_experts: int, num_rows: int) -> tuple[int, int, int, int]:
    """``(vec, lanes, R, C)``: ATen's row order (``row_order``) and the
    ``[R, rows, C]`` tile ``_row_sum`` takes for E padded to a power of 2."""
    vec, lanes = row_order(num_experts, num_rows)
    ep = triton.next_power_of_2(num_experts)
    r = ep // (vec * lanes) if vec == 4 else 1
    return vec, lanes, r, ep // r


def forward(scores_TE, routing_map_TE, padding_mask_T):
    """``counts_E``, ``prob_sums_E`` and each token's L1 norm ``norm_T``
    (fp32, for the backward)."""
    num_rows, num_experts = scores_TE.shape
    device = scores_TE.device
    counts_E = torch.empty(num_experts, device=device, dtype=torch.float32)
    prob_sums_E = torch.empty_like(counts_E)
    norm_T = torch.empty(num_rows, device=device, dtype=torch.float32)
    has_mask = padding_mask_T is not None
    vec, lanes, r, c = _tile(num_experts, num_rows)
    # A [T, E] whose byte offsets pass 32 bits sums over tokens in row
    # pieces (ATen's 32-bit indexing), each piece's sum added in order.
    for k, (start, n) in enumerate(row_pieces(num_rows, num_experts, element_size=4)):
        height, ctas, stride = column_sum_config(n, num_experts, device)
        part = partials(2, num_experts, height, ctas, device)
        _forward_kernel[(ctas,)](
            scores_TE[start : start + n],
            routing_map_TE[start : start + n],
            padding_mask_T[start : start + n] if has_mask else scores_TE,
            norm_T[start : start + n],
            part,
            n,
            stride,
            part.shape[-1],
            EPS,
            E=num_experts,
            R=r,
            C=c,
            BH=height,
            VEC=vec,
            W=lanes,
            HAS_MASK=has_mask,
            num_warps=4,
            **_LAUNCH,
        )
        cb = min(r * c, max(1, 32 // height), 128)
        _final_kernel[(triton.cdiv(num_experts, cb), 2)](
            part,
            counts_E,
            prob_sums_E,
            ctas,
            part.shape[-1],
            E=num_experts,
            BH=height,
            CB=cb,
            UNROLL=_FINAL_UNROLL,
            ACCUMULATE=k > 0,
            num_warps=max(1, min(16, height * cb // 32)),
            **_LAUNCH,
        )
    return counts_E, prob_sums_E, norm_T


def backward(grad_prob_sums_E, scores_TE, padding_mask_T, norm_T):
    """The scores' gradient."""
    num_rows, num_experts = scores_TE.shape
    grad_TE = torch.empty_like(scores_TE)
    vec, lanes, r, c = _tile(num_experts, num_rows)
    has_mask = padding_mask_T is not None
    # Tuned at 16k and 256k tokens: one token per warp with vectors (E >=
    # 128), else 4.
    block_rows = 4 if vec == 4 else 16
    _backward_kernel[(triton.cdiv(num_rows, block_rows),)](
        scores_TE,
        padding_mask_T if has_mask else scores_TE,
        norm_T,
        grad_prob_sums_E.contiguous(),
        grad_TE,
        num_rows,
        EPS,
        E=num_experts,
        R=r,
        C=c,
        BM=block_rows,
        VEC=vec,
        W=lanes,
        HAS_MASK=has_mask,
        num_warps=4,
        **_LAUNCH,
    )
    return grad_TE
