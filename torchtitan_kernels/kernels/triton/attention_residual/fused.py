# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A Gluon forward for ``attention_residual`` that reads each value from DRAM
once (``kernels.py``'s rows and output kernels read it twice), with the same
roundings in the same order (``kernels.py``'s docstring spells them out).

Persistent, one CTA per SM, each taking tokens pid, pid + grid, ...; its warps
specialize:

- a loader warp streams the CTA's rows (token, entry) into a ring of row slots
  in shared memory with TMA, a row into a slot once the slot is free;
- row workers, two warps each, compute each row's rstd and score from its
  slot, each a row sum over D in ATen's order: lane x of the 32 holds the
  row's columns 4 x + 128 k + e (k = 0, 1, ...) in accumulator e; the two
  warps split the lanes, 16 each, so a thread holds two accumulators as one
  pair for the packed fp32 instructions; then ``((a0 + a1) + a2) + a3`` per
  lane and the halving tree over the lanes;
- a softmax warp runs ATen's warp softmax over a token's scores (one entry per
  lane) once all its rows are done;
- the output warps (the default partition) then sum the token's entries from
  its slots (entry m into accumulator m % 4) and free the slots.

A token's rows stay in their slots from the load to the output, so a few
tokens are in flight per SM (2.8 at 5 entries, 1.6 at 9). It takes bf16
values with D a multiple of 1024, at least 16 rows (ATen's 32-lane row sums),
a block residual with at least one entry, 16-byte aligned rows and strides,
and at least ``MIN_TOKENS`` tokens (``takes``); ``kernels.py`` runs its own
kernels on the rest.
"""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.extra import libdevice
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# No compiler contraction, libdevice's expf without flushing denormals; as
# kernels.py's launches.
_LAUNCH = {"enable_fp_fusion": False, "enable_reflect_ftz": False}

_BOX = 1024  # columns per TMA copy: a [4, 256] box of a row viewed [D / 256, 256]
_RW = 2  # warps per row worker
_ROW_WORKERS = 4
_OUT_WARPS = 4
# Shared memory a CTA can have, less this, holds the slots and the score
# weight; the rest holds the per-token scalars (barriers, scores,
# probabilities: under 1 KiB) and the compiler's scratch.
_SMEM_RESERVED = 2048
# Fewer tokens than this run kernels.py's kernels: with a few tokens per SM
# the per-token chain (load, rows, softmax, output) is exposed, and
# kernels.py's row-parallel kernels are as fast (1024 tokens) or faster.
MIN_TOKENS = 2048


@gluon.jit
def _unpack(x):
    # two bf16 in one register (element 0 low) -> two fp32, exactly. $0 is
    # written before $2's second read: early-clobber outputs (=&r) keep them
    # in registers apart from the input.
    return gl.inline_asm_elementwise(
        "{ shl.b32 $0, $2, 16; and.b32 $1, $2, 0xFFFF0000; }",
        "=&r,=&r,r",
        [x],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _mul(a, b):
    # a * b, two multiplies per instruction, each rounded as the scalar one
    return gl.inline_asm_elementwise(
        "{ .reg .b64 ra, rb, rd; mov.b64 ra, {$2, $3}; mov.b64 rb, {$4, $5}; "
        "mul.rn.f32x2 rd, ra, rb; mov.b64 {$0, $1}, rd; }",
        "=r,=r,r,r,r,r",
        [a, b],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _add(a, b):
    # a + b, two adds per instruction, each rounded as the scalar one
    return gl.inline_asm_elementwise(
        "{ .reg .b64 ra, rb, rd; mov.b64 ra, {$2, $3}; mov.b64 rb, {$4, $5}; "
        "add.rn.f32x2 rd, ra, rb; mov.b64 {$0, $1}, rd; }",
        "=r,=r,r,r,r,r",
        [a, b],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _rsqrt(v):
    # ATen's rsqrt (rsqrtf): rsqrt.approx.f32, denormals kept
    return gl.inline_asm_elementwise(
        "rsqrt.approx.f32 $0, $1;", "=r,r", [v], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _bcast(x, n: gl.constexpr, layout: gl.constexpr):
    # the scalar x as [n]: -0 + x is x for every x, signed zeros included
    return gl.full([n], -0.0, gl.float32, layout) + x


@gluon.jit
def _pick2(u, h: gl.constexpr):
    # u: [32, 2] -> u[:, h], exactly (x + -0 is x)
    sel = gl.arange(0, 2, layout=gl.SliceLayout(0, u.type.layout))
    return gl.sum(gl.where(gl.expand_dims(sel, 0) == h, u, -0.0), axis=1)


@gluon.jit
def _lane_total(acc):
    # acc: [128] (lane x: columns 4 x .. 4 x + 3, its accumulators a0 .. a3)
    # -> ((a0 + a1) + a2) + a3 per lane, then ATen's halving tree over the 32
    # lanes (each step adds two values, so its order is fixed); a scalar
    u0, u1 = gl.split(gl.reshape(acc, [32, 2, 2]))  # (a0, a2) and (a1, a3)
    s = ((_pick2(u0, 0) + _pick2(u1, 0)) + _pick2(u0, 1)) + _pick2(u1, 1)
    s = gl.sum(gl.reshape(s, [2, 16]), axis=0)
    s = gl.sum(gl.reshape(s, [2, 8]), axis=0)
    s = gl.sum(gl.reshape(s, [2, 4]), axis=0)
    s = gl.sum(gl.reshape(s, [2, 2]), axis=0)
    return gl.sum(s, axis=0)


@gluon.jit
def _tree(x, MP: gl.constexpr):
    # [MP] -> ATen's halving tree over MP lanes (lane i takes i + MP / 2 first)
    if MP >= 32:
        x = gl.sum(gl.reshape(x, [2, 16]), axis=0)
    if MP >= 16:
        x = gl.sum(gl.reshape(x, [2, 8]), axis=0)
    if MP >= 8:
        x = gl.sum(gl.reshape(x, [2, 4]), axis=0)
    if MP >= 4:
        x = gl.sum(gl.reshape(x, [2, 2]), axis=0)
    return gl.sum(x, axis=0)


@gluon.jit
def _piece(buf, s, pc, NPC: gl.constexpr):
    # columns [1024 pc, 1024 (pc + 1)) of the row in slot s
    return buf.index(s * NPC + pc).reinterpret(
        gl.bfloat16, [1024], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )


@gluon.jit
def _load_row(
    bdesc,
    pdesc,
    bar,
    buf,
    s,
    t,
    m,
    N: gl.constexpr,
    NPC: gl.constexpr,
    HAS_PARTIAL: gl.constexpr,
):
    # TMA copies of row (t, m) into slot s, completing on bar
    mbarrier.expect(bar, NPC * 2048)
    if HAS_PARTIAL:
        if m == N:
            for pc in gl.static_range(NPC):
                tma.async_load(pdesc, [t, 0, pc * 4, 0], bar, buf.index(s * NPC + pc))
        else:
            for pc in gl.static_range(NPC):
                tma.async_load(bdesc, [t, m, pc * 4, 0], bar, buf.index(s * NPC + pc))
    else:
        for pc in gl.static_range(NPC):
            tma.async_load(bdesc, [t, m, pc * 4, 0], bar, buf.index(s * NPC + pc))


@gluon.jit
def _num_tokens(T, nprog):
    pid = gl.program_id(0)
    return pid, (T - pid + nprog - 1) // nprog


@gluon.jit
def _store_score_weight(swb, PW, NW, SW, NPC: gl.constexpr):
    # ATen's multiply of the two fp32 weights, as native runs it, into shared
    # memory; the first CTA also writes it for the backward
    L: gl.constexpr = gl.BlockedLayout([8], [32], [gl.num_warps()], [0])
    for pc in gl.static_range(NPC):
        c = pc * 1024 + gl.arange(0, 1024, layout=L)
        sw = gl.load(NW + c).to(gl.float32) * gl.load(PW + c).to(gl.float32)
        swb.index(pc).store(sw)
        if gl.program_id(0) == 0:
            gl.store(SW + c, sw)


@gluon.jit
def _loader(
    bdesc,
    pdesc,
    buf,
    full,
    empty,
    T,
    nprog,
    M: gl.constexpr,
    N: gl.constexpr,
    NSLOT: gl.constexpr,
    NPC: gl.constexpr,
    HAS_PARTIAL: gl.constexpr,
):
    # this CTA's rows in order, row q into slot q % NSLOT once it's free
    pid, n_local = _num_tokens(T, nprog)
    for q in range(n_local * M):
        s = q % NSLOT
        if q >= NSLOT:
            mbarrier.wait(empty.index(s), ((q // NSLOT) - 1) & 1)
        _load_row(
            bdesc,
            pdesc,
            full.index(s),
            buf,
            s,
            pid + (q // M) * nprog,
            q % M,
            N,
            NPC,
            HAS_PARTIAL,
        )


@gluon.jit
def _row_worker(
    buf,
    swb,
    full,
    rowdone,
    scores,
    RSTD,
    T,
    nprog,
    factor,
    eps,
    M: gl.constexpr,
    NSLOT: gl.constexpr,
    NPC: gl.constexpr,
    TB: gl.constexpr,
    MP: gl.constexpr,
    P: gl.constexpr,
    p: gl.constexpr,
):
    # rows p, p + P, ...: rstd, then the score, each a row sum in ATen's order
    pid, n_local = _num_tokens(T, nprog)
    L: gl.constexpr = gl.BlockedLayout([2], [32], [2], [0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [2], [0])
    for q in range(p, n_local * M, P):
        s = q % NSLOT
        mbarrier.wait(full.index(s), (q // NSLOT) & 1)
        acc = gl.zeros([128], gl.float32, L)
        for pc in range(NPC):
            row = _piece(buf, s, pc, NPC)
            for k in gl.static_range(8):
                x = _unpack(row.slice(k * 128, 128).load(L))
                acc = _add(acc, _mul(x, x))
        rstd = _rsqrt(_lane_total(acc) * factor + eps)
        rstd_b = _bcast(rstd, 128, L)
        acc = gl.zeros([128], gl.float32, L)
        for pc in range(NPC):
            row = _piece(buf, s, pc, NPC)
            sw = swb.index(pc)
            for k in gl.static_range(8):
                keys = _mul(_unpack(row.slice(k * 128, 128).load(L)), rstd_b)
                acc = _add(acc, _mul(keys, sw.slice(k * 128, 128).load(L)))
        score = _lane_total(acc)
        i = q // M
        gl.store(RSTD + (pid + i * nprog).to(gl.int64) * M + q % M, rstd)
        scores.index((i % TB) * MP + q % M).store(_bcast(score, 1, L1))
        gl.barrier()
        mbarrier.arrive(rowdone.index(i % TB))


@gluon.jit
def _softmax(
    rowdone,
    probsrdy,
    scores,
    probs_smem,
    PROBS,
    T,
    nprog,
    M: gl.constexpr,
    TB: gl.constexpr,
    MP: gl.constexpr,
):
    # one warp: ATen's warp softmax over each token's scores, one entry per
    # lane (the padding masked), expf, the halving-tree sum, IEEE division
    pid, n_local = _num_tokens(T, nprog)
    L: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sc = scores.reinterpret(gl.float32, [TB, MP], flat)
    pr = probs_smem.reinterpret(gl.float32, [TB, MP], flat)
    j = gl.arange(0, MP, layout=L)
    for i in range(n_local):
        b = i % TB
        mbarrier.wait(rowdone.index(b), (i // TB) & 1)
        s = gl.where(j < M, sc.index(b).load(L), float("-inf"))
        e = libdevice.exp(s - gl.max(s, axis=0))
        probs = gl.div_rn(e, _bcast(_tree(e, MP), MP, L))
        gl.store(PROBS + (pid + i * nprog).to(gl.int64) * M + j, probs, mask=j < M)
        pr.index(b).store(probs)
        gl.barrier()
        mbarrier.arrive(probsrdy.index(b))


@gluon.jit
def _output(
    buf,
    empty,
    probsrdy,
    probs_smem,
    OUT,
    T,
    nprog,
    M: gl.constexpr,
    NSLOT: gl.constexpr,
    NPC: gl.constexpr,
    TB: gl.constexpr,
    MP: gl.constexpr,
):
    # the default partition: per token, sum_m probs[m] * v[m] into accumulator
    # m % 4 from the slots, then frees them
    pid, n_local = _num_tokens(T, nprog)
    NW: gl.constexpr = gl.num_warps()
    L: gl.constexpr = gl.BlockedLayout([1024 // (32 * NW)], [32], [NW], [0])
    LP: gl.constexpr = gl.BlockedLayout([MP], [32], [NW], [0])  # each thread all
    pr = probs_smem.reinterpret(
        gl.float32, [TB, MP], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    cols = gl.arange(0, 1024, layout=L)
    j = gl.arange(0, MP, layout=LP)
    for i in range(n_local):
        b = i % TB
        mbarrier.wait(probsrdy.index(b), (i // TB) & 1)
        probs = pr.index(b).load(LP)
        ps = ()
        for m in gl.static_range(M):
            ps = ps + (_bcast(gl.sum(gl.where(j == m, probs, -0.0), axis=0), 1024, L),)
        out = OUT + (pid + i * nprog).to(gl.int64) * (NPC * 1024)
        for pc in range(NPC):
            a0 = gl.zeros([1024], gl.float32, L)
            a1 = gl.zeros([1024], gl.float32, L)
            a2 = gl.zeros([1024], gl.float32, L)
            a3 = gl.zeros([1024], gl.float32, L)
            for m in gl.static_range(M):
                x = _piece(buf, (i * M + m) % NSLOT, pc, NPC).load(L)
                y = _mul(_unpack(x), ps[m])
                if m % 4 == 0:
                    a0 = _add(a0, y)
                elif m % 4 == 1:
                    a1 = _add(a1, y)
                elif m % 4 == 2:
                    a2 = _add(a2, y)
                else:
                    a3 = _add(a3, y)
            o = _add(_add(_add(a0, a1), a2), a3)
            gl.store(out + pc * 1024 + cols, o.to(gl.bfloat16))
        gl.barrier()
        for m in gl.static_range(M):
            mbarrier.arrive(empty.index((i * M + m) % NSLOT))


@gluon.jit
def _forward_kernel(
    bdesc,
    pdesc,
    PW,
    NW,
    SW,
    RSTD,
    PROBS,
    OUT,
    T,
    nprog,
    factor,
    eps,
    M: gl.constexpr,
    N: gl.constexpr,
    NPC: gl.constexpr,
    NSLOT: gl.constexpr,
    TB: gl.constexpr,
    MP: gl.constexpr,
    HAS_PARTIAL: gl.constexpr,
    REGS: gl.constexpr,
):
    MB: gl.constexpr = mbarrier.MBarrierLayout()
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    buf = gl.allocate_shared_memory(
        gl.bfloat16, [NSLOT * NPC, 1, 1, 4, 256], bdesc.layout
    )
    swb = gl.allocate_shared_memory(gl.float32, [NPC, 1024], flat)
    full = gl.allocate_shared_memory(gl.int64, [NSLOT, 1], MB)
    empty = gl.allocate_shared_memory(gl.int64, [NSLOT, 1], MB)
    rowdone = gl.allocate_shared_memory(gl.int64, [TB, 1], MB)
    probsrdy = gl.allocate_shared_memory(gl.int64, [TB, 1], MB)
    scores = gl.allocate_shared_memory(gl.float32, [TB * MP, 1], flat)
    probs = gl.allocate_shared_memory(gl.float32, [TB * MP, 1], flat)
    for s in gl.static_range(NSLOT):
        mbarrier.init(full.index(s), count=1)
        mbarrier.init(empty.index(s), count=1)
    for b in gl.static_range(TB):
        mbarrier.init(rowdone.index(b), count=M)
        mbarrier.init(probsrdy.index(b), count=1)
    _store_score_weight(swb, PW, NW, SW, NPC)
    gl.barrier()
    P: gl.constexpr = 4  # the row workers below (_ROW_WORKERS)
    gl.warp_specialize(
        [
            (
                _output,
                (buf, empty, probsrdy, probs, OUT, T, nprog, M, NSLOT, NPC, TB, MP),
            ),
            (
                _loader,
                (
                    bdesc,
                    pdesc,
                    buf,
                    full,
                    empty,
                    T,
                    nprog,
                    M,
                    N,
                    NSLOT,
                    NPC,
                    HAS_PARTIAL,
                ),
            ),
            (
                _softmax,
                (rowdone, probsrdy, scores, probs, PROBS, T, nprog, M, TB, MP),
            ),
            (
                _row_worker,
                (
                    buf,
                    swb,
                    full,
                    rowdone,
                    scores,
                    RSTD,
                    T,
                    nprog,
                    factor,
                    eps,
                    M,
                    NSLOT,
                    NPC,
                    TB,
                    MP,
                    P,
                    0,
                ),
            ),
            (
                _row_worker,
                (
                    buf,
                    swb,
                    full,
                    rowdone,
                    scores,
                    RSTD,
                    T,
                    nprog,
                    factor,
                    eps,
                    M,
                    NSLOT,
                    NPC,
                    TB,
                    MP,
                    P,
                    1,
                ),
            ),
            (
                _row_worker,
                (
                    buf,
                    swb,
                    full,
                    rowdone,
                    scores,
                    RSTD,
                    T,
                    nprog,
                    factor,
                    eps,
                    M,
                    NSLOT,
                    NPC,
                    TB,
                    MP,
                    P,
                    2,
                ),
            ),
            (
                _row_worker,
                (
                    buf,
                    swb,
                    full,
                    rowdone,
                    scores,
                    RSTD,
                    T,
                    nprog,
                    factor,
                    eps,
                    M,
                    NSLOT,
                    NPC,
                    TB,
                    MP,
                    P,
                    3,
                ),
            ),
        ],
        [1, 1, 2, 2, 2, 2],
        [REGS, REGS, REGS, REGS, REGS, REGS],
    )


def _slots(dim: int, device: torch.device) -> int:
    # row slots that fit next to the score weight (14 on GB300 at D = 7168)
    smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    return (smem - _SMEM_RESERVED - 4 * dim) // (2 * dim)


def _regs(warps: int) -> int:
    # registers per thread with every warp resident (one CTA per SM)
    warps = -(-warps // 4) * 4
    return min(255, 65536 // (32 * warps)) // 8 * 8


def _aligned(t: torch.Tensor, strides) -> bool:
    return t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in strides)


def takes(bres, part, sp_t, row_lanes: int) -> bool:
    """Whether ``forward`` runs these values (``kernels._values``'s outputs;
    ``row_lanes``: ATen's lanes per row); else ``kernels.py``'s kernels do."""
    num_tokens, num_blocks, dim = bres.shape
    entries = num_blocks + (part is not bres)
    return (
        num_tokens >= MIN_TOKENS
        and num_blocks >= 1
        and dim % _BOX == 0
        and row_lanes == 32
        and entries <= _slots(dim, bres.device)
        and _aligned(bres, (bres.stride(0), bres.stride(1)))
        and (part is bres or _aligned(part, (sp_t,)))
        and torch.cuda.get_device_capability(bres.device)[0] >= 10
    )


def _descriptors(bres, part, has_partial):
    num_tokens, num_blocks, dim = bres.shape
    layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=16, rank=4)
    box = [1, 1, 4, 256]
    shape = [num_tokens, num_blocks, dim // 256, 256]
    bdesc = TensorDescriptor(
        bres, shape, [bres.stride(0), bres.stride(1), 256, 1], box, layout
    )
    if not has_partial:
        return bdesc, bdesc
    # the partial block as [T, 1, D / 256, 256]: the size-1 dim's stride is
    # never used
    pshape = [num_tokens, 1, dim // 256, 256]
    pdesc = TensorDescriptor(part, pshape, [part.stride(0), dim, 256, 1], box, layout)
    return bdesc, pdesc


def forward(bres, part, has_partial, proj_D, norm_D, factor, eps):
    """``out_TD``, ``rstd_R``, ``probs_R``, ``sw_D``, as ``kernels.forward``."""
    num_tokens, num_blocks, dim = bres.shape
    entries = num_blocks + has_partial
    dev = bres.device
    bdesc, pdesc = _descriptors(bres, part, has_partial)
    rows = num_tokens * entries
    sw_D = torch.empty(dim, device=dev, dtype=torch.float32)
    rstd_R = torch.empty(rows, device=dev, dtype=torch.float32)
    probs_R = torch.empty(rows, device=dev, dtype=torch.float32)
    out_TD = torch.empty(num_tokens, dim, device=dev, dtype=bres.dtype)
    nprog = min(num_tokens, torch.cuda.get_device_properties(dev).multi_processor_count)
    slots = _slots(dim, dev)
    regs = _regs(_OUT_WARPS + 2 + _RW * _ROW_WORKERS)
    _forward_kernel[(nprog,)](
        bdesc,
        pdesc,
        proj_D,
        norm_D,
        sw_D,
        rstd_R,
        probs_R,
        out_TD,
        num_tokens,
        nprog,
        factor,
        eps,
        M=entries,
        N=num_blocks,
        NPC=dim // _BOX,
        NSLOT=slots,
        TB=-(-slots // entries) + 2,
        MP=triton.next_power_of_2(entries),
        HAS_PARTIAL=has_partial,
        REGS=regs,
        num_warps=_OUT_WARPS,
        maxnreg=regs,
        **_LAUNCH,
    )
    return out_TD, rstd_R, probs_R, sw_D
