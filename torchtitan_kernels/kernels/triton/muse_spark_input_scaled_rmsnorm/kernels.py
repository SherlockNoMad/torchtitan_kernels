# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``muse_spark_input_scaled_rmsnorm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) runs ``scaled = (weight + gain_center) * x`` as two bf16
elementwise kernels, torch's native CuTe-DSL RMSNorm (torch._native) on
``scaled`` without a weight, and in backward that RMSNorm's input gradient,
``grad_x = grad_scaled * (weight + gain_center)`` and
``grad_weight = (grad_scaled * x).sum_to_size(weight)`` (ATen's reduction over
rows). These kernels do the elementwise work and the norm in one pass per
direction and reproduce the norm's arithmetic order exactly
(``kernels/triton/rmsnorm_order.py``, 8 bf16 per vector):

- the fma chains run over (scaled, scaled) forward and (scaled * rstd, grad)
  backward;
- forward ``out = bf16(scaled * rstd)``; backward ``mean = div.rn(s, D)`` and
  ``grad_scaled = bf16(fma(-(scaled * rstd), mean, grad) * rstd)`` (the norm
  folds that multiply into the subtraction when it has no weight);
- the weight gradient sums the same bf16 product native forms,
  ``grad_scaled * x``, over rows in the order of its ``sum_to_size(weight)``,
  ATen's column sum (``kernels/triton/column_sum_order.py``), cast to bf16
  once. Its thread (warp y, CTA z) adds rows ``y + z BH + (4 j + i) stride``
  into accumulator i: ``P = 4 stride`` sequential fp32 sums, here "chains",
  chain c over rows c, c + P, c + 2 P, .. The backward kernel runs one
  program per chain (a few per program for narrow rows): it takes the
  chain's rows in that order, writes each row's ``grad_x`` and adds its
  product into the chain's fp32 sums in registers, so the product never goes
  to memory. ATen's adds of each CTA's 4 BH chains (``store_partials``) and
  of the CTAs (``combine_partials``) finish the sum, per row piece. When
  ATen's sum runs one CTA per column block (below 1024 rows at the model's
  D), its 4 BH chains are too few programs: the backward kernel then takes
  one row per program and stores its bf16 product, and the partial kernel
  adds the rows in ATen's order.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with; other
torch builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from torchtitan_kernels.kernels.triton.column_sum_order import (
    column_sum_config,
    combine,
    combine_partials,
    partials,
    row_pieces,
    store_partials,
)
from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
)

_VEC = 8  # bf16 elements per 16-byte vector
# The weight gradient's CTA sums: elements per program over the chains,
# columns per program over the rows.
_PARTIAL_ELEMENTS = 2048
_ROW_COLUMNS = 512
# Every launch: no fma contraction, libdevice without flushing.
_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}


@triton.jit
def _scaled(x, w, gain_center):
    # bf16((bf16(w + gain_center)) * x), as native's two elementwise kernels
    ws = (w.to(tl.float32) + gain_center).to(tl.bfloat16)
    return ws, (ws.to(tl.float32) * x.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _forward_kernel(
    X,
    W,
    OUT,
    RSTD,
    gain_center,
    eps,
    T,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < T
    lane = tl.arange(0, L)
    e = tl.arange(0, 8)
    s = tl.zeros([BM, L], tl.float32)
    blocks = ()
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        x = tl.load(X + rows[:, None, None] * D + col, mask=mask, other=0.0)
        w = tl.load(W + col, mask=col < D, other=0.0)
        _, scaled = _scaled(x, w, gain_center)
        # Kept in bf16 (exact) for the second pass: half the registers.
        blocks = blocks + (scaled,)
        scaled = scaled.to(tl.float32)
        s = fma_chain(scaled, scaled, s, BM, L, 8)
    total = row_sum(s, BM, L)
    rstd = rsqrt_approx_ftz(tl.math.div_rn(total, tl.full([BM], D, tl.float32)) + eps)
    tl.store(RSTD + rows, rstd, mask=row_mask)
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        mask = row_mask[:, None, None] & (col < D)
        out = blocks[k].to(tl.float32) * rstd[:, None, None]
        tl.store(
            OUT + rows[:, None, None] * D + col, out.to(OUT.dtype.element_ty), mask=mask
        )


@triton.jit
def _f32(v):
    # bf16 -> fp32, exact (a bf16 is an fp32's high half), two per asm: the
    # low element shifted up, the high one masked. The compiler's conversion
    # spends an instruction more on the high one.
    # Outputs are early-clobber (=&): the asm writes outputs before it has read all inputs.
    return tl.inline_asm_elementwise(
        "shl.b32 $0, $2, 16;\n\tand.b32 $1, $2, -65536;",
        "=&r,=&r,r",
        [v],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _prefetch_l2(ptrs, NBYTES: tl.constexpr):
    # Starts loading NBYTES from each address into L2: no registers, no
    # wait. One prefetch per warp when its lanes pass the same address.
    nbytes = tl.full(ptrs.shape, NBYTES, tl.int32)
    return tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;",
        "=r,l,r",
        [ptrs, nbytes],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _gain_kernel(W, WS, gain_center, D, BLOCK: tl.constexpr):
    # bf16(weight + gain_center), native's first elementwise kernel, for the
    # backward kernel to load; its launch may start at once.
    gdc_launch_dependents()
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = cols < D
    w = tl.load(W + cols, mask=m, other=0.0)
    tl.store(WS + cols, (w.to(tl.float32) + gain_center).to(tl.bfloat16), mask=m)


@triton.jit
def _backward_kernel(
    GRAD,
    X,
    WS,
    RSTD,
    GRAD_X,
    CHAIN,
    T,
    P,
    D: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    # Program b takes chains b BM + [0, BM) of the weight gradient's column
    # sum, chain c the rows c, c + P, c + 2 P, .. in order: per row, grad_x,
    # and bf16(grad_scaled * x) added into the chain's fp32 sums (from +0, a
    # masked row adds +0), stored at the end. P = T: one row per chain, its
    # product stored in bf16 (exact).
    UNMASKED: tl.constexpr = BM == 1 and D % (8 * L) == 0
    chains = tl.program_id(0) * BM + tl.arange(0, BM)
    chain_ok = chains < P
    first = chains.to(tl.int64)
    lane = tl.arange(0, L)
    e = tl.arange(0, 8)
    sums = ()
    for _ in tl.static_range(K):
        sums = sums + (tl.zeros([BM, L, 8], tl.float32),)
    # The gain kernel's output and the inputs come from earlier launches.
    gdc_wait()
    rstd_next = tl.load(RSTD + first, mask=chain_ok & (first < T), other=0.0)
    for j in range(0, tl.cdiv(T - tl.program_id(0) * BM, P)):
        rows = first + j * P
        row_mask = chain_ok & (rows < T)
        rstd = rstd_next
        # The next row's rstd now, its x and grad into L2 (warp w a slice).
        rstd_next = tl.load(RSTD + rows + P, mask=row_mask & (rows + P < T), other=0.0)
        if PREFETCH:
            WARPS: tl.constexpr = L // 32
            ahead = tl.where(rows + P < T, rows + P, rows)
            off = ahead[:, None] * D + ((lane // 32) * (D // WARPS))[None, :]
            _prefetch_l2(X + off, D // WARPS * 2)
            _prefetch_l2(GRAD + off, D // WARPS * 2)
        r3 = rstd[:, None, None]
        s = tl.zeros([BM, L], tl.float32)
        xs = ()
        gs = ()
        for k in tl.static_range(K):
            col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
            offs = rows[:, None, None] * D + col
            if UNMASKED:
                x = tl.load(X + offs)
                g = tl.load(GRAD + offs)
                ws = tl.load(WS + col)
            else:
                mask = row_mask[:, None, None] & (col < D)
                x = tl.load(X + offs, mask=mask, other=0.0)
                g = tl.load(GRAD + offs, mask=mask, other=0.0)
                ws = tl.load(WS + col, mask=col < D, other=0.0)
            scaled = (ws.to(tl.float32) * x.to(tl.float32)).to(tl.bfloat16)
            xs = xs + (x,)
            gs = gs + (g,)
            s = fma_chain(_f32(scaled) * r3, _f32(g), s, BM, L, 8)
        mean = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], D, tl.float32))[
            :, None, None
        ]
        new_sums = ()
        for k in tl.static_range(K):
            col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
            offs = rows[:, None, None] * D + col
            x = xs[k]
            if UNMASKED:
                ws = tl.load(WS + col)
            else:
                mask = row_mask[:, None, None] & (col < D)
                ws = tl.load(WS + col, mask=col < D, other=0.0)
            scaled = (ws.to(tl.float32) * x.to(tl.float32)).to(tl.bfloat16)
            xh = _f32(scaled) * r3
            grad_scaled = (tl.fma(-xh, mean, _f32(gs[k])) * r3).to(tl.bfloat16)
            gsf = grad_scaled.to(tl.float32)
            grad_x = (gsf * ws.to(tl.float32)).to(GRAD_X.dtype.element_ty)
            prod = _f32((gsf * x.to(tl.float32)).to(tl.bfloat16))
            if UNMASKED:
                tl.store(GRAD_X + offs, grad_x)
            else:
                tl.store(GRAD_X + offs, grad_x, mask=mask)
                prod = tl.where(mask, prod, 0.0)
            new_sums = new_sums + (sums[k] + prod,)
        sums = new_sums
    for k in tl.static_range(K):
        col = (k * L + lane)[None, :, None] * 8 + e[None, None, :]
        tl.store(
            CHAIN + first[:, None, None] * D + col,
            sums[k],
            mask=chain_ok[:, None, None] & (col < D),
        )
    gdc_launch_dependents()


@triton.jit(do_not_specialize=["stride"])
def _weight_grad_partial_kernel(
    CHAIN,
    PART,
    T,
    stride,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    ROWS: tl.constexpr,
):
    # CTA z of ATen's sum. Its warp y's accumulator i is chain y + z BH + i
    # stride of the backward kernel, added as ATen adds them. With ROWS, the
    # backward kernel stored the T rows' bf16 products instead: warp y adds
    # rows y + z BH + (4 j + i) stride into accumulator i, from +0 (a masked
    # row adds +0).
    gdc_wait()
    gdc_launch_dependents()
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    z = tl.program_id(1)
    cmask = cols < D
    m = cmask[None, :]
    if ROWS:
        start = tl.arange(0, BH) + z * BH
        a0 = tl.zeros([BH, CB], tl.float32)
        a1 = tl.zeros([BH, CB], tl.float32)
        a2 = tl.zeros([BH, CB], tl.float32)
        a3 = tl.zeros([BH, CB], tl.float32)
        # stride * D in 32 bits (stride = BH <= 128 here): with it in 64,
        # the compiler serializes the 4 loads, 1.3x slower.
        step = stride * D
        for j in range(0, tl.cdiv(T, 4 * stride)):
            r = start + 4 * j * stride
            p = CHAIN + r.to(tl.int64)[:, None] * D + cols[None, :]
            p0 = tl.load(p, mask=(r < T)[:, None] & m, other=0.0)
            p1 = tl.load(p + step, mask=(r + stride < T)[:, None] & m, other=0.0)
            p2 = tl.load(
                p + 2 * step, mask=(r + 2 * stride < T)[:, None] & m, other=0.0
            )
            p3 = tl.load(
                p + 3 * step, mask=(r + 3 * stride < T)[:, None] & m, other=0.0
            )
            a0 += p0.to(tl.float32)
            a1 += p1.to(tl.float32)
            a2 += p2.to(tl.float32)
            a3 += p3.to(tl.float32)
    else:
        c = (tl.arange(0, BH) + z * BH).to(tl.int64)[:, None] * D + cols[None, :]
        step = stride.to(tl.int64) * D
        a0 = tl.load(CHAIN + c, mask=m, other=0.0)
        a1 = tl.load(CHAIN + c + step, mask=m, other=0.0)
        a2 = tl.load(CHAIN + c + 2 * step, mask=m, other=0.0)
        a3 = tl.load(CHAIN + c + 3 * step, mask=m, other=0.0)
    store_partials(PART, a0, a1, a2, a3, z, cols, cmask, part_strides, BH, CB)


@triton.jit
def _weight_grad_final_kernel(
    PART,
    SUMS,
    GRAD_W,
    ctas,
    part_strides,
    D: tl.constexpr,
    BH: tl.constexpr,
    CB: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    # The last row piece's combine, added to the earlier pieces' fp32 sums
    # with ACCUMULATE, then cast to bf16 once, as ATen's sum does.
    gdc_wait()
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    cmask = cols < D
    s = combine_partials(PART, ctas, cols, cmask, part_strides, BH, CB, 16)
    if ACCUMULATE:
        s = tl.load(SUMS + cols, mask=cmask, other=0.0) + s
    tl.store(GRAD_W + cols, s.to(GRAD_W.dtype.element_ty), mask=cmask)


def covers(x_TD, weight_D) -> bool:
    """Whether these kernels take the inputs: contiguous bf16 x [T, D] (any
    T, zero included), 16-byte aligned (native's RMSNorm takes another path
    otherwise), and weight [D], with D a multiple of 8 up to 16384."""
    return (
        x_TD.dtype == torch.bfloat16
        and weight_D.dtype == torch.bfloat16
        and x_TD.dim() == 2
        and weight_D.shape == (x_TD.shape[1],)
        and x_TD.shape[1] % _VEC == 0
        and x_TD.shape[1] <= 16384
        and x_TD.is_contiguous()
        and weight_D.is_contiguous()
        and x_TD.storage_offset() % _VEC == 0
    )


def forward(
    x_TD,
    weight_D,
    *,
    gain_center: float,
    eps: float,
    rows_per_program=None,
    num_warps=None,
):
    """``(out_TD, rstd_T)``: ``rms_norm((weight + gain_center) * x)`` and the
    per-row rstd that ``backward`` takes."""
    t, d = x_TD.shape
    out = torch.empty_like(x_TD)
    rstd = torch.empty(t, device=x_TD.device, dtype=torch.float32)
    lanes = forward_lanes(d)
    # Launch shape only (the arithmetic order doesn't depend on it), tuned at
    # D = 4096 and 8192 on GB300: 64 lanes per program up to 64 lanes per
    # row; from 128, two rows in 4 warps.
    bm = rows_per_program or (max(1, 64 // lanes) if lanes <= 64 else 2)
    _forward_kernel[(triton.cdiv(t, bm),)](
        x_TD,
        weight_D,
        out,
        rstd,
        gain_center,
        eps,
        t,
        D=d,
        L=lanes,
        K=triton.cdiv(d, _VEC * lanes),
        BM=bm,
        num_warps=num_warps or max(1, min(4, bm * lanes // 32)),
        **_OPTIONS,
    )
    return out, rstd


def backward(grad_TD, x_TD, weight_D, rstd_T, *, gain_center: float):
    """``(grad_x_TD, grad_weight_D)`` for ``forward``'s output gradient."""
    t, d = x_TD.shape
    grad_x = torch.empty_like(x_TD)
    if t == 0:
        # The sum over no rows (the rank's routed experts got no tokens): +0,
        # as ATen's sum_to_size gives.
        return grad_x, torch.zeros_like(weight_D)
    dev = x_TD.device
    lanes = backward_lanes(d, 2)
    # Launch shape only: one chain (row) at a time per program from 64 lanes
    # per row, a few chains per program below.
    bm = max(1, 64 // lanes)
    warps = max(1, bm * lanes // 32)
    # The rows' L2 prefetch: one chain per program, each warp's slice of a
    # row whole 16-byte units, at 16-byte aligned addresses (a misaligned
    # one faults; the gradient can be).
    prefetch = (
        bm == 1
        and d % (_VEC * warps) == 0
        and x_TD.data_ptr() % 16 == 0
        and grad_TD.data_ptr() % 16 == 0
    )
    gain = torch.empty_like(weight_D)
    _gain_kernel[(triton.cdiv(d, 1024),)](
        weight_D, gain, gain_center, d, BLOCK=1024, num_warps=4, **_OPTIONS
    )
    grad_w = torch.empty_like(weight_D)
    sums = torch.empty(1, d, device=dev, dtype=torch.float32)
    pieces = row_pieces(t, d, element_size=2)
    for k, (row0, n) in enumerate(pieces):
        height, ctas, stride = column_sum_config(n, d, dev)
        # One CTA's sum (below 1024 rows at the model's D) has too few chains
        # (4 height) to run one per program: a chain per row instead, its
        # bf16 product, which the partial kernel adds in ATen's order.
        per_row = ctas == 1
        chains = n if per_row else 4 * stride
        dtype = torch.bfloat16 if per_row else torch.float32
        chain = torch.empty(chains, d, device=dev, dtype=dtype)
        rows = slice(row0, row0 + n)
        _backward_kernel[(triton.cdiv(chains, bm),)](
            grad_TD[rows],
            x_TD[rows],
            gain,
            rstd_T[rows],
            grad_x[rows],
            chain,
            n,
            chains,
            D=d,
            L=lanes,
            K=triton.cdiv(d, _VEC * lanes),
            BM=bm,
            PREFETCH=prefetch and not per_row,
            num_warps=warps,
            launch_pdl=True,
            **_OPTIONS,
        )
        part = partials(1, d, height, ctas, dev)
        if per_row:
            cb, part_warps = _ROW_COLUMNS, 8
        else:
            cb = min(triton.next_power_of_2(d), max(1, _PARTIAL_ELEMENTS // height))
            part_warps = max(1, min(8, height * cb // 256))
        _weight_grad_partial_kernel[(triton.cdiv(d, cb), ctas)](
            chain,
            part,
            n,
            stride,
            part.stride(),
            D=d,
            BH=height,
            CB=cb,
            ROWS=per_row,
            num_warps=part_warps,
            launch_pdl=True,
            **_OPTIONS,
        )
        if k < len(pieces) - 1:
            combine(part, sums, ctas, accumulate=k > 0)
            continue
        cb = min(triton.next_power_of_2(d), max(1, 32 // height), 128)
        _weight_grad_final_kernel[(triton.cdiv(d, cb),)](
            part,
            sums,
            grad_w,
            ctas,
            part.stride(),
            D=d,
            BH=height,
            CB=cb,
            ACCUMULATE=k > 0,
            num_warps=max(1, min(16, height * cb // 32)),
            launch_pdl=True,
            **_OPTIONS,
        )
    return grad_x, grad_w
