# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``residual_sum_and_rmsnorm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) runs ``h = residual + delta`` as ATen's bf16 add (an fp32
sum, rounded to bf16), then ``F.rms_norm(h, (D,), weight, eps)``, which on
sm_90 and newer is torch's native CuTe-DSL fused RMSNorm (torch._native)
with the bf16 weight. Its backward runs that kernel's input and weight
gradients, and autograd adds the input gradient to ``h``'s tangent (a bf16
add). These kernels reproduce the fused kernel's order
(``kernels/triton/rmsnorm_order.py``, 8 bf16 per vector), with lanes and
vectors as ``[1, L, 8]`` blocks of a row:

- forward (``forward_lanes`` per row): ``h = bf16(residual + delta)``, the
  fma chain over ``(h, h)``, ``rstd = rsqrt.approx.ftz(div.rn(s, D) +
  eps)`` and ``out = bf16((h * rstd) * w)``;
- input gradient (``backward_lanes`` per row): ``xh = h * rstd``,
  ``wdy = dy * w``, the fma chain over ``(xh, wdy)``, ``mean = div.rn(s,
  D)`` and ``dx = bf16(fma(-xh, mean, wdy) * rstd)``; from 4 vectors per
  lane (a 64-byte fragment per thread, a partial vector counted whole:
  D > 3072 here) the fused kernel folds ``dy * w`` (exact for bf16) into
  the subtraction instead, so ``xh * mean`` rounds on its own:
  ``dx = bf16((wdy - xh * mean) * rstd)`` (with a frozen weight only from
  D = 4096, where its launch config reloads ``dy``). Then
  ``grad_in = bf16(grad_h + dx)``, the gradient of both ``residual`` and
  ``delta``;
- weight gradient (the fused kernel's): ``weight_grad_programs`` programs,
  program ``b`` walking rows ``b, b + programs, ...`` and adding
  ``fma(dy, xh, acc)`` from +0 per column (a row per tile from D = 520).
  Rows up to 512 wide share its 128-thread tiles, ``128 / lanes`` rows:
  program ``b`` walks tiles ``b, b + programs, ...``, each row slot of a
  tile keeps its own sum and the slots add in order into the partial. The
  input gradient runs in that same persistent grid, so each program ends
  with its partial; ``reduce_rows_kernel`` sums the partials and casts the
  sum to bf16.

Every fma above is written out; the compiler contracts nothing else
(``enable_fp_fusion=False``), and no library call flushes denormals
(``enable_reflect_ftz=False``): only ``rsqrt.approx.ftz`` does, as native's.
The launch shapes (warps, pipelining stages) never change the bits.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The order is a property
of torch's native kernels, the compiler they are built with and, for the
weight gradient, the SM count; other builds or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    halving_tree,
    reduce_rows_kernel,
    reduce_rows_layout,
    row_sum,
    rsqrt_approx_ftz,
    weight_grad_programs,
)

_VEC = tl.constexpr(8)  # bf16 elements per 16-byte vector
# The widest MODEL_DIMS. Past it the fused kernel's forward takes 256 lanes
# per row, which rmsnorm_order.forward_lanes doesn't model.
_MAX_D = 16384
# Bytes per thread of the fused backward's row fragment (its vectors per
# lane, a partial vector counted whole) from which its compiled kernel folds
# dy * w into the input gradient's subtraction. From 64 its launch config
# reloads dy from shared memory after the row sum (reload_wdy); that config
# counts the row's bytes per thread rounded down (48 at D = 3080), yet with
# 4 vectors per lane the kernel folds dy * w at every D in (3072, 4096) too.
# Without the weight's gradient (a frozen weight: no partial to hold) it
# folds dy * w only where the config reloads dy, and xh * mean below that.
_DY_RELOAD_BYTES = 64
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
_MAX_VECTORS_IN_REGS = 3
# The fused backward's threads per tile: rows narrower than this many lanes
# (up to 512 wide) share a tile, 128 / lanes rows.
_TILE_THREADS = 128
# Up to this many rows the forward rereads h and the weight from cache: with
# few rows, rows in flight matter more than the extra cache reads (tuned on
# GB300: 2-10% faster at 4k rows, even at 8k, 1% slower at 16k).
_REREAD_MAX_ROWS = 8192
# Past this many vectors per lane (D = 16384) it rereads at any row count:
# holding h and the weight there spills (255 registers), and the kernel slows
# by 10% when the SM clock drops, as right after a training step's GEMMs
# (GB300: 0.90-0.93x time there, 1.00-1.02x on an idle GPU from 12k rows).
_HOLD_MAX_VECTORS = 15
# Up to this many rows the backward's pipelined loads (no prefetch) read
# their rows with evict_first: up to 5% faster at 4k and 16k rows, 1-3%
# slower at 64k from D = 2880 (GB300).
_EVICT_FIRST_MAX_ROWS = 32768
# The output gradient's alignment, in bytes, that native's RMSNorm backward
# needs to run the fused kernel these kernels model (its row alignment,
# gcd(2 D, 16), with D a multiple of 8). On an output gradient at a 2-, 4- or
# 8-byte offset it runs ATen's own RMSNorm backward instead (below 2^24
# elements; past that it copies the gradient to an aligned buffer), whose
# order differs; the alignment of h's gradient and of the inputs changes
# nothing.
_GRAD_OUT_ALIGN = 16


@triton.jit
def _cols(k, L: tl.constexpr):
    # [1, L, 8]: the columns of each lane c's k-th vector, (k * L + c) * 8 + e
    lane = tl.arange(0, L)
    return (k * L + lane)[None, :, None] * _VEC + tl.arange(0, _VEC)[None, None, :]


@triton.jit
def _load_weight(W, k, D: tl.constexpr, L: tl.constexpr):
    col = _cols(k, L)
    return tl.load(W + col, mask=col < D, other=0.0).to(tl.float32)


@triton.jit
def _forward_kernel(
    RES,
    DELTA,
    W,
    H,
    OUT,
    RSTD,
    eps,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    REREAD: tl.constexpr,
):
    # One row per program. Every load is issued before the first store: a
    # store between two loads keeps the compiler from hoisting the second.
    # With REREAD, the output pass rereads h and the weight from cache
    # instead of holding them: fewer registers, more rows in flight.
    base = tl.program_id(0).to(tl.int64) * D
    evict: tl.constexpr = "evict_first" if REREAD else ""
    rs = ()
    ds = ()
    ws = ()
    for k in tl.static_range(K):
        col = _cols(k, L)
        mask = col < D
        rs = rs + (
            tl.load(RES + base + col, mask=mask, other=0.0, eviction_policy=evict),
        )
        ds = ds + (
            tl.load(DELTA + base + col, mask=mask, other=0.0, eviction_policy=evict),
        )
    if not REREAD:
        for k in tl.static_range(K):
            col = _cols(k, L)
            ws = ws + (tl.load(W + col, mask=col < D, other=0.0),)
    s = tl.zeros([1, L], tl.float32)
    hs = ()
    for k in tl.static_range(K):
        col = _cols(k, L)
        h = (rs[k].to(tl.float32) + ds[k].to(tl.float32)).to(tl.bfloat16)
        tl.store(H + base + col, h, mask=col < D)
        hs = hs + (h,)
        x = h.to(tl.float32)
        # Columns past D load 0: fma(0, 0, s) leaves s.
        s = fma_chain(x, x, s, 1, L, _VEC)
    rstd = rsqrt_approx_ftz(
        tl.math.div_rn(row_sum(s, 1, L), tl.full([1], D, tl.float32)) + eps
    )
    tl.store(RSTD + tl.program_id(0) + tl.arange(0, 1), rstd)
    r3 = rstd[:, None, None]
    if REREAD:
        # h's stores are visible to every thread of the program.
        tl.debug_barrier()
        hs = ()
        for k in tl.static_range(K):
            col = _cols(k, L)
            mask = col < D
            hs = hs + (
                tl.load(H + base + col, mask=mask, other=0.0, eviction_policy=evict),
            )
            ws = ws + (
                tl.load(W + col, mask=mask, other=0.0, eviction_policy="evict_last"),
            )
    for k in tl.static_range(K):
        col = _cols(k, L)
        out = (hs[k].to(tl.float32) * r3) * ws[k].to(tl.float32)
        tl.store(OUT + base + col, out.to(tl.bfloat16), mask=col < D)


@triton.jit
def _row_sum_one_exchange(s, L: tl.constexpr):
    # rmsnorm_order.row_sum's sum (a halving tree within each warp, then one
    # over the warps' sums), with the warps' sums gathered into every thread
    # at once: one shared-memory exchange and barrier instead of one per
    # halving step. Same additions, same bits.
    LANES: tl.constexpr = 32 if L > 32 else L
    W: tl.constexpr = L // LANES
    s = halving_tree(s, 1, W, LANES)  # [1, W]: warp w's sum
    if W == 8:
        # [1, c, b, a] for warp 4 a + 2 b + c: s[w] + s[w + 4], then + 2, + 1
        v = tl.permute(tl.reshape(s, [1, 2, 2, 2]), (0, 3, 2, 1))
        a0, a1 = tl.split(v)
        b0, b1 = tl.split(a0 + a1)
        c0, c1 = tl.split(b0 + b1)
        v = c0 + c1
    elif W == 4:
        v = tl.permute(tl.reshape(s, [1, 2, 2]), (0, 2, 1))
        a0, a1 = tl.split(v)
        b0, b1 = tl.split(a0 + a1)
        v = b0 + b1
    elif W == 2:
        a0, a1 = tl.split(tl.reshape(s, [1, 2]))
        v = a0 + a1
    else:
        v = tl.reshape(s, [1])
    return v


@triton.jit
def _prefetch_l2(P, NBYTES: tl.constexpr):
    # Thread 0 starts a bulk copy of NBYTES at P (16-byte aligned) into L2:
    # no registers, no wait.
    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\t.reg .u32 t;\n\tmov.u32 t, %tid.x;\n\t"
        "setp.eq.u32 p, t, 0;\n\t"
        "@p cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;\n\t}",
        "=r,l,r",
        [P, tl.full([1], NBYTES, tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _backward_kernel(
    GRAD_OUT,
    GRAD_H,
    H,
    W,
    RSTD,
    GRAD_IN,
    PART,
    T,
    programs,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    FOLD_XH: tl.constexpr,
    STAGES: tl.constexpr,
    W_IN_REGS: tl.constexpr,
    PREFETCH: tl.constexpr,
    EVICT: tl.constexpr,
):
    # Program b is the fused kernel's weight-gradient program b: it visits
    # rows b, b + programs, ... in order, writes each row's input gradient
    # and keeps the running fma of dy * xh per column, its partial. With
    # PREFETCH, each row starts the next one's L2 prefetch, and h's gradient
    # loads after the row's chain (the registers held across the chain go to
    # the chain's loads instead). EVICT: the rows' eviction policy (each is
    # read once).
    pid = tl.program_id(0)
    accs = ()
    ws = ()
    for k in tl.static_range(K):
        accs = accs + (tl.zeros([1, L, _VEC], tl.float32),)
        if W_IN_REGS:
            ws = ws + (_load_weight(W, k, D, L),)
    for r in tl.range(pid, T, programs, num_stages=STAGES):
        base = r.to(tl.int64) * D
        rstd = tl.load(RSTD + r + tl.arange(0, 1))
        r3 = rstd[:, None, None]
        xs = ()
        dys = ()
        ghs = ()
        for k in tl.static_range(K):
            col = _cols(k, L)
            mask = col < D
            xs = xs + (
                tl.load(H + base + col, mask=mask, other=0.0, eviction_policy=EVICT),
            )
            dys = dys + (
                tl.load(
                    GRAD_OUT + base + col,
                    mask=mask,
                    other=0.0,
                    eviction_policy=EVICT,
                ),
            )
            if not PREFETCH:
                ghs = ghs + (
                    tl.load(
                        GRAD_H + base + col,
                        mask=mask,
                        other=0.0,
                        eviction_policy=EVICT,
                    ),
                )
        if PREFETCH:
            if r + programs < T:
                nxt = (r + programs).to(tl.int64) * D
                _prefetch_l2(H + nxt, D * 2)
                _prefetch_l2(GRAD_OUT + nxt, D * 2)
                _prefetch_l2(GRAD_H + nxt, D * 2)
        # Only the bf16 loads stay live across the row sum: xh and wdy are
        # recomputed after it (the same bits).
        s = tl.zeros([1, L], tl.float32)
        for k in tl.static_range(K):
            w = ws[k] if W_IN_REGS else _load_weight(W, k, D, L)
            xh = xs[k].to(tl.float32) * r3
            s = fma_chain(xh, dys[k].to(tl.float32) * w, s, 1, L, _VEC)
        if PREFETCH:
            for k in tl.static_range(K):
                col = _cols(k, L)
                ghs = ghs + (
                    tl.load(
                        GRAD_H + base + col,
                        mask=col < D,
                        other=0.0,
                        eviction_policy=EVICT,
                    ),
                )
        mean = tl.math.div_rn(_row_sum_one_exchange(s, L), tl.full([1], D, tl.float32))
        mean = mean[:, None, None]
        new_accs = ()
        for k in tl.static_range(K):
            col = _cols(k, L)
            mask = col < D
            w = ws[k] if W_IN_REGS else _load_weight(W, k, D, L)
            dy = dys[k].to(tl.float32)
            xh = xs[k].to(tl.float32) * r3
            if FOLD_XH:
                dx = tl.fma(-xh, mean, dy * w) * r3
            else:
                dx = (dy * w - xh * mean) * r3
            grad_in = ghs[k].to(tl.float32) + dx.to(tl.bfloat16).to(tl.float32)
            tl.store(GRAD_IN + base + col, grad_in.to(tl.bfloat16), mask=mask)
            new_accs = new_accs + (tl.fma(dy, xh, accs[k]),)
        accs = new_accs
    for k in tl.static_range(K):
        col = _cols(k, L)
        tl.store(PART + pid.to(tl.int64) * D + col, accs[k], mask=col < D)


@triton.jit
def _slots_sum(acc, BM: tl.constexpr, L: tl.constexpr):
    # [BM, L, 8] -> [1, L, 8]: the row slots added in order,
    # ((acc[0] + acc[1]) + acc[2]) + ... (each slot alone is exact: a slot's
    # accumulator, from +0, is never -0)
    slot = tl.arange(0, BM)[:, None, None]
    out = tl.sum(tl.where(slot == 0, acc, 0.0), axis=0)
    for i in tl.static_range(1, BM):
        out = out + tl.sum(tl.where(slot == i, acc, 0.0), axis=0)
    return tl.reshape(out, [1, L, _VEC])


@triton.jit
def _backward_tiles_kernel(
    GRAD_OUT,
    GRAD_H,
    H,
    W,
    RSTD,
    GRAD_IN,
    PART,
    T,
    programs,
    D: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
):
    # Rows up to 512 wide, one vector per lane: the fused kernel's 128
    # threads take tiles of BM = 128 / L rows. Program b walks tiles b,
    # b + programs, ...; row slot i of tile t is row t * BM + i and keeps
    # its own fma(dy, xh, acc) from +0 (a row past T adds fma(0, 0, acc),
    # acc itself); the program's partial is its slots added in order. The
    # input gradient folds xh * mean, as the fused kernel does for a
    # fragment under 64 bytes.
    pid = tl.program_id(0)
    col = _cols(0, L)
    cmask = col < D
    w = tl.load(W + col, mask=cmask, other=0.0).to(tl.float32)
    slot = tl.arange(0, BM)
    acc = tl.zeros([BM, L, _VEC], tl.float32)
    for t in tl.range(pid, tl.cdiv(T, BM), programs):
        rows = t.to(tl.int64) * BM + slot
        rmask = rows < T
        offs = rows[:, None, None] * D + col
        m = rmask[:, None, None] & cmask
        dy = tl.load(GRAD_OUT + offs, mask=m, other=0.0).to(tl.float32)
        gh = tl.load(GRAD_H + offs, mask=m, other=0.0).to(tl.float32)
        r3 = tl.load(RSTD + rows, mask=rmask, other=0.0)[:, None, None]
        xh = tl.load(H + offs, mask=m, other=0.0).to(tl.float32) * r3
        wdy = dy * w
        s = fma_chain(xh, wdy, tl.zeros([BM, L], tl.float32), BM, L, _VEC)
        mean = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], D, tl.float32))
        dx = tl.fma(-xh, mean[:, None, None], wdy) * r3
        grad_in = gh + dx.to(tl.bfloat16).to(tl.float32)
        tl.store(GRAD_IN + offs, grad_in.to(tl.bfloat16), mask=m)
        acc = tl.fma(dy, xh, acc)
    tl.store(PART + pid.to(tl.int64) * D + col, _slots_sum(acc, BM, L), mask=cmask)


def covers(residual_TD, delta_TD, weight_D) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 ``residual_TD``
    and ``delta_TD`` [T, D] with T >= 1, and a contiguous bf16 ``weight_D``
    [D], with D a multiple of 8 up to 16384 (where native's add feeds the
    fused RMSNorm, whose order these kernels model)."""
    return (
        residual_TD.dtype == torch.bfloat16
        and delta_TD.dtype == torch.bfloat16
        and weight_D.dtype == torch.bfloat16
        and residual_TD.dim() == 2
        and delta_TD.shape == residual_TD.shape
        and weight_D.shape == (residual_TD.shape[1],)
        and residual_TD.shape[0] >= 1
        and residual_TD.shape[1] % _VEC.value == 0
        and residual_TD.shape[1] <= _MAX_D
        and residual_TD.is_contiguous()
        and delta_TD.is_contiguous()
        and weight_D.is_contiguous()
    )


def forward(residual_TD, delta_TD, weight_D, *, eps: float):
    """``(h_TD, out_TD, rstd_T)``: the residual sum, its RMSNorm, and the
    per-row rstd that ``backward`` takes."""
    t, d = residual_TD.shape
    h = torch.empty_like(residual_TD)
    out = torch.empty_like(residual_TD)
    rstd = torch.empty(t, device=residual_TD.device, dtype=torch.float32)
    lanes = forward_lanes(d)
    vectors = triton.cdiv(d, _VEC.value * lanes)
    _forward_kernel[(t,)](
        residual_TD,
        delta_TD,
        weight_D,
        h,
        out,
        rstd,
        eps,
        D=d,
        L=lanes,
        K=vectors,
        REREAD=t <= _REREAD_MAX_ROWS or vectors > _HOLD_MAX_VECTORS,
        num_warps=max(1, lanes // 32),
        **_OPTIONS,
    )
    return h, out, rstd


def _backward_launch(d: int) -> tuple[int, int, bool]:
    # (warps, stages, prefetch) per program, tuned on GB300 at 4k to 64k
    # rows, on an idle GPU and right after a training step's GEMMs; launch
    # shape only. Stages: loads in flight (Triton's software pipelining).
    # Prefetch: the next row's L2 prefetch instead, past D = 5120 (from 6144
    # the pipelined loads' shared memory leaves one program per SM).
    # A narrow row runs its lanes on fewer warps, more lanes per thread.
    for limit, launch in (
        (1024, (1, 3, False)),
        (2048, (2, 3, False)),
        (3072, (4, 4, False)),
        (5120, (4, 3, False)),
        (8192, (4, 1, True)),
    ):
        if d <= limit:
            return launch
    return 8, 1, True


def backward(grad_out_TD, grad_h_TD, h_TD, weight_D, rstd_T, *, weight_grad: bool):
    """``(grad_in_TD, grad_weight_D)``: the gradient of ``residual_TD`` (and
    of ``delta_TD``), and of ``weight_D``. ``weight_grad``: whether native's
    backward computes the weight's gradient (the weight requires grad), which
    changes its input gradient's rounding at D in (3072, 4096). Without it
    the weight's gradient is a placeholder autograd drops (the kernels' sum,
    or zeros on native's ops)."""
    t, d = h_TD.shape
    if grad_out_TD.data_ptr() % _GRAD_OUT_ALIGN:
        # Native's ops on native's operands (rstd is the fused forward's, bit
        # for bit) with native's output mask: native's bits by construction,
        # whichever kernel it picks.
        grad_x_TD, grad_w = torch.ops.aten._fused_rms_norm_backward(
            grad_out_TD, h_TD, [d], rstd_T.view(t, 1), weight_D, [True, weight_grad]
        )
        if not weight_grad:
            grad_w = torch.zeros_like(weight_D)
        return grad_h_TD + grad_x_TD, grad_w
    dev = h_TD.device
    grad_in = torch.empty_like(h_TD)
    lanes = backward_lanes(d, 2)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    programs = weight_grad_programs(t, d, sm_count)
    part = torch.empty(programs, d, device=dev, dtype=torch.float32)
    vectors = triton.cdiv(d, _VEC.value * lanes)
    if lanes < _TILE_THREADS:
        _backward_tiles_kernel[(programs,)](
            grad_out_TD,
            grad_h_TD,
            h_TD,
            weight_D,
            rstd_T,
            grad_in,
            part,
            t,
            programs,
            D=d,
            L=lanes,
            BM=_TILE_THREADS // lanes,
            num_warps=_TILE_THREADS // 32,
            **_OPTIONS,
        )
        return grad_in, _reduce_partials(part, weight_D, programs, d)
    # The fused kernel's fragment bytes per thread against _DY_RELOAD_BYTES:
    # with the weight's gradient its vectors per lane, without it the reload
    # config's count (elements per thread, rounded down).
    frag = vectors * _VEC.value if weight_grad else d // lanes
    fold_xh = frag * h_TD.element_size() < _DY_RELOAD_BYTES
    warps, stages, prefetch = _backward_launch(d)
    # The bulk prefetch faults on an address that isn't 16-byte aligned (a
    # gradient can be; rows are whole 16-byte units).
    prefetch = (
        prefetch and grad_out_TD.data_ptr() % 16 == 0 and grad_h_TD.data_ptr() % 16 == 0
    )
    _backward_kernel[(programs,)](
        grad_out_TD,
        grad_h_TD,
        h_TD,
        weight_D,
        rstd_T,
        grad_in,
        part,
        t,
        programs,
        D=d,
        L=lanes,
        K=vectors,
        FOLD_XH=fold_xh,
        STAGES=stages,
        # Up to 3 vectors per lane the weight stays in registers across
        # rows; past that it costs more registers than its loads.
        W_IN_REGS=vectors <= _MAX_VECTORS_IN_REGS,
        PREFETCH=prefetch,
        EVICT="evict_first" if prefetch or t <= _EVICT_FIRST_MAX_ROWS else "",
        num_warps=warps,
        **_OPTIONS,
    )
    return grad_in, _reduce_partials(part, weight_D, programs, d)


def _reduce_partials(part, weight_D, programs, d):
    # The weight gradient: the partials' sum in the fused kernel's order, in
    # the weight's dtype.
    grad_w = torch.empty_like(weight_D)
    cols, threads = reduce_rows_layout(programs, d)
    reduce_rows_kernel[(triton.cdiv(d, cols),)](
        part,
        grad_w,
        programs,
        d,
        COLS=cols,
        THREADS=threads,
        num_warps=threads // 32,
        **_OPTIONS,
    )
    return grad_w
