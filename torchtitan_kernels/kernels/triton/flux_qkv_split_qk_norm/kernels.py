# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``flux_qkv_split_qk_norm`` that match its native
reference bit for bit on the validated environment below.

Native (eager) copies the query and key heads out of the fused qkv, runs
torch's native CuTe-DSL RMSNorm with a weight (torch._native) on each (rows of
K = 128 bf16) and returns the value as a view. Its backward runs that norm's
input and weight gradients for the query and the key, and stacks the three
gradients into the contiguous qkv gradient. These kernels do the forward in
one launch and the backward in one pass plus the weight gradients' final
sums, rounding where native rounds:

- RMSNorm in the fused kernel's order (``kernels/triton/rmsnorm_order.py``):
  a row of 128 bf16 is 16 lanes of one 16-byte vector each; each lane adds an
  fp32 fma chain over its 8 elements from +0, and the lanes combine by
  halving tree. ``rstd = rsqrt.approx.ftz(div.rn(s, K) + eps)``,
  ``out = bf16((x * rstd) * w)``.
- Input gradient: ``rstd`` recomputed in the forward's order (native saves
  the forward's), the chain over ``(x * rstd, dy * w)``,
  ``mean = div.rn(s, K)``, ``dx = bf16(fma(-(x * rstd), mean, dy * w) * rstd)``.
- Weight gradient: native's persistent grid of ``min(M, 16 * SMs)`` programs
  over the M = B * L * H rows of the query, and the same over the key's;
  program ``p`` walks 8-row tiles ``p``, ``p + programs``, ...; each of its 8
  row slots accumulates ``fma(dy, x * rstd, acc)`` over its tiles, and the
  slots add in order 0..7 into the program's partial. ``reduce_rows_kernel``
  sums the partials per column, and each weight's gradient is that, rounded
  once to bf16. One program here runs two of native's programs, each of
  both norms.
- The value is a copy forward, and its gradient a copy into the qkv
  gradient.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103, 152 SMs), Triton 3.9.0. The norm's order is a
property of torch's native kernels and the compiler they are built with, and
the weight gradient's blocking of the SM count; other torch builds,
cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    reduce_rows_kernel,
    reduce_rows_layout,
    row_sum,
    rsqrt_approx_ftz,
    weight_grad_programs,
)

_HEAD_DIM = 128  # the head dim of every Flux flavor (MODEL_DIMS)
_LANES = forward_lanes(_HEAD_DIM)  # 16: one 16-byte vector (8 bf16) per lane
# The backward's lanes are the forward's, so it recomputes rstd in the
# forward's order; native's backward tile is its 128 threads' rows.
assert backward_lanes(_HEAD_DIM, 2) == _LANES
_TILE_ROWS = 128 // _LANES
# The kernels decode a row's token in int32 (addresses are int64).
_MAX_TOKENS = 2**31 - 1
# No fma contraction (every fma above is written out), and no flushed
# denormals.
_OPTIONS = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
# Launch shapes, tuned on GB300; they don't change the bits.
_FORWARD_ROWS, _FORWARD_WARPS = 16, 2
# The backward: native's programs per program, warps, and loop stages.
_BACKWARD_PROGRAMS_PER_PROGRAM, _BACKWARD_WARPS, _BACKWARD_STAGES = 2, 8, 3


@triton.jit
def _token_head(rows, seq_len, H: tl.constexpr):
    # rows of [B, L, H] (int64) -> (image, token in the image, head), int64;
    # the token count fits int32 (covers).
    n = rows // H
    h = rows - n * H
    n32 = n.to(tl.int32)
    b = n32 // seq_len
    return b.to(tl.int64), (n32 - b * seq_len).to(tl.int64), n, h


@triton.jit
def _columns(L: tl.constexpr):
    # [1, L, 8]: lane c's vector, columns 8 c + e
    return (tl.arange(0, L)[:, None] * 8 + tl.arange(0, 8)[None, :])[None, :, :]


@triton.jit
def _rstd(x, eps, BM: tl.constexpr, L: tl.constexpr):
    s = fma_chain(x, x, tl.zeros([BM, L], tl.float32), BM, L, 8)
    mean_square = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], 8 * L, tl.float32))
    return rsqrt_approx_ftz(mean_square + eps)[:, None, None]


@triton.jit
def _forward_kernel(
    QKV,
    WQ,
    WK,
    Q,
    KEY,
    V,
    num_rows,
    seq_len,
    stride_b,
    stride_l,
    eps_q,
    eps_k,
    H: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
):
    # Programs: the query's row blocks, then the key's, then the value's.
    D: tl.constexpr = 8 * L
    num_blocks = tl.cdiv(num_rows, BM)
    part = tl.program_id(0) // num_blocks
    rows = (tl.program_id(0) - part * num_blocks).to(tl.int64) * BM + tl.arange(0, BM)
    b, l, _, h = _token_head(rows, seq_len, H)
    col = _columns(L)
    mask = (rows < num_rows)[:, None, None]
    src = QKV + (b * stride_b + l * stride_l + (part * H + h) * D)[:, None, None] + col
    dst = (rows * D)[:, None, None] + col
    if part == 2:
        tl.store(V + dst, tl.load(src, mask=mask), mask=mask)
    else:
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        if part == 0:
            w = tl.load(WQ + col).to(tl.float32)
            y = (x * _rstd(x, eps_q, BM, L)) * w
            tl.store(Q + dst, y.to(tl.bfloat16), mask=mask)
        else:
            w = tl.load(WK + col).to(tl.float32)
            y = (x * _rstd(x, eps_k, BM, L)) * w
            tl.store(KEY + dst, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _norm_backward(x, dy, w, eps, BM: tl.constexpr, L: tl.constexpr):
    # (dx in bf16, x * rstd)
    rstd = _rstd(x, eps, BM, L)
    xh = x * rstd
    wdy = dy * w
    s = fma_chain(xh, wdy, tl.zeros([BM, L], tl.float32), BM, L, 8)
    mean = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], 8 * L, tl.float32))
    return (tl.fma(-xh, mean[:, None, None], wdy) * rstd).to(tl.bfloat16), xh


@triton.jit
def _slot_sums(acc, G: tl.constexpr, L: tl.constexpr):
    # [G * 8, L, 8] row-slot accumulators of G native programs -> [G, L, 8]:
    # each program's slots 0..7 added in order
    a = tl.reshape(acc, [G, 8, L, 8])
    u = tl.permute(tl.reshape(a, [G, 2, 2, 2, L, 8]), (0, 4, 5, 1, 2, 3))
    c0, c1 = tl.split(u)
    b00, b01 = tl.split(c0)
    b10, b11 = tl.split(c1)
    r0, r4 = tl.split(b00)
    r2, r6 = tl.split(b01)
    r1, r5 = tl.split(b10)
    r3, r7 = tl.split(b11)
    return ((((((r0 + r1) + r2) + r3) + r4) + r5) + r6) + r7


@triton.jit
def _backward_kernel(
    QKV,
    WQ,
    WK,
    DQ,
    DK,
    DV,
    GRAD_QKV,
    PART,
    num_rows,
    num_programs,
    seq_len,
    stride_b,
    stride_l,
    dq_b,
    dq_l,
    dq_h,
    dk_b,
    dk_l,
    dk_h,
    dv_b,
    dv_l,
    dv_h,
    eps_q,
    eps_k,
    H: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    STAGES: tl.constexpr,
    G: tl.constexpr,
):
    # This program is native's backward programs first .. first + G - 1 of
    # the query's norm and of the key's (see the module docstring): at each
    # step, program first + g's next tile is tile + g, so the step's G tiles
    # are adjacent rows. GRAD_QKV is contiguous [B, L, 3 H D]; PART is [2,
    # num_programs, D], the query's partials, then the key's.
    D: tl.constexpr = 8 * L
    R: tl.constexpr = G * BM
    first = tl.program_id(0) * G
    col = _columns(L)
    wq = tl.load(WQ + col).to(tl.float32)
    wk = tl.load(WK + col).to(tl.float32)
    acc_q = tl.zeros([R, L, 8], tl.float32)
    acc_k = tl.zeros([R, L, 8], tl.float32)
    # The last program can hold fewer than G of native's programs.
    in_program = first + tl.arange(0, R) // BM < num_programs
    num_tiles = tl.cdiv(num_rows, BM)
    for tile in tl.range(first, num_tiles, num_programs, num_stages=STAGES):
        rows = tile.to(tl.int64) * BM + tl.arange(0, R)
        b, l, n, h = _token_head(rows, seq_len, H)
        # Rows past num_rows add fma(0, 0, acc) == acc (acc starts at +0 and
        # stays off -0).
        mask = ((rows < num_rows) & in_program)[:, None, None]
        src = QKV + (b * stride_b + l * stride_l + h * D)[:, None, None] + col
        dst = GRAD_QKV + (n * (3 * H * D) + h * D)[:, None, None] + col
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(
            DQ + (b * dq_b + l * dq_l + h * dq_h)[:, None, None] + col,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        dx, xh = _norm_backward(x, dy, wq, eps_q, R, L)
        tl.store(dst, dx, mask=mask)
        acc_q = tl.fma(dy, xh, acc_q)
        x = tl.load(src + H * D, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(
            DK + (b * dk_b + l * dk_l + h * dk_h)[:, None, None] + col,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        dx, xh = _norm_backward(x, dy, wk, eps_k, R, L)
        tl.store(dst + H * D, dx, mask=mask)
        acc_k = tl.fma(dy, xh, acc_k)
        dv = tl.load(
            DV + (b * dv_b + l * dv_l + h * dv_h)[:, None, None] + col, mask=mask
        )
        tl.store(dst + 2 * H * D, dv, mask=mask)
    programs = first + tl.arange(0, G)
    out = PART + (programs.to(tl.int64) * D)[:, None, None] + col
    mask = (programs < num_programs)[:, None, None]
    tl.store(out, _slot_sums(acc_q, G, L), mask=mask)
    tl.store(out + num_programs.to(tl.int64) * D, _slot_sums(acc_k, G, L), mask=mask)


def covers(qkv, query_weight_K, key_weight_K, *, num_heads) -> bool:
    """Whether these kernels take the inputs: bf16 qkv [B, L, 3 * H * 128]
    with unit channel stride and 1 to 2^31 - 1 tokens (B * L), and contiguous
    bf16 weights [128]. Native runs another kernel for a weight of another
    dtype or layout (ATen's RMSNorm), whose bits aren't checked."""
    if qkv.dtype != torch.bfloat16 or qkv.dim() != 3 or qkv.stride(2) != 1:
        return False
    num_images, seq_len, channels = qkv.shape
    if num_heads < 1 or channels != 3 * num_heads * _HEAD_DIM:
        return False
    if not 0 < num_images * seq_len <= _MAX_TOKENS:
        return False
    return all(
        w.dtype == torch.bfloat16
        and tuple(w.shape) == (_HEAD_DIM,)
        and w.is_contiguous()
        for w in (query_weight_K, key_weight_K)
    )


def _eps(eps: float | None) -> float:
    # Native's default: fp32's machine epsilon.
    return torch.finfo(torch.float32).eps if eps is None else eps


def forward(qkv, query_weight_K, key_weight_K, *, num_heads, query_eps, key_eps):
    """``(q_BLHK, k_BLHK, v_BLHV)``, contiguous."""
    num_images, seq_len, _ = qkv.shape
    shape = (num_images, seq_len, num_heads, _HEAD_DIM)
    q_BLHK, k_BLHK, v_BLHV = (qkv.new_empty(shape) for _ in range(3))
    num_rows = num_images * seq_len * num_heads
    grid = (3 * triton.cdiv(num_rows, _FORWARD_ROWS),)
    _forward_kernel[grid](
        qkv,
        query_weight_K,
        key_weight_K,
        q_BLHK,
        k_BLHK,
        v_BLHV,
        num_rows,
        seq_len,
        qkv.stride(0),
        qkv.stride(1),
        _eps(query_eps),
        _eps(key_eps),
        H=num_heads,
        L=_LANES,
        BM=_FORWARD_ROWS,
        num_warps=_FORWARD_WARPS,
        **_OPTIONS,
    )
    return q_BLHK, k_BLHK, v_BLHV


def backward(
    grad_q_BLHK,
    grad_k_BLHK,
    grad_v_BLHV,
    qkv,
    query_weight_K,
    key_weight_K,
    *,
    num_heads,
    query_eps,
    key_eps,
):
    """``qkv``'s gradient (contiguous) and both weights' (bf16), from output
    gradients with unit channel stride."""
    num_images, seq_len, channels = qkv.shape
    num_rows = num_images * seq_len * num_heads
    grad_qkv = qkv.new_empty(num_images, seq_len, channels)
    sm_count = torch.cuda.get_device_properties(qkv.device).multi_processor_count
    programs = weight_grad_programs(num_rows, _HEAD_DIM, sm_count)
    partial = torch.empty(
        2, programs, _HEAD_DIM, device=qkv.device, dtype=torch.float32
    )
    _backward_kernel[(triton.cdiv(programs, _BACKWARD_PROGRAMS_PER_PROGRAM),)](
        qkv,
        query_weight_K,
        key_weight_K,
        grad_q_BLHK,
        grad_k_BLHK,
        grad_v_BLHV,
        grad_qkv,
        partial,
        num_rows,
        programs,
        seq_len,
        qkv.stride(0),
        qkv.stride(1),
        *grad_q_BLHK.stride()[:3],
        *grad_k_BLHK.stride()[:3],
        *grad_v_BLHV.stride()[:3],
        _eps(query_eps),
        _eps(key_eps),
        H=num_heads,
        L=_LANES,
        BM=_TILE_ROWS,
        STAGES=_BACKWARD_STAGES,
        G=_BACKWARD_PROGRAMS_PER_PROGRAM,
        num_warps=_BACKWARD_WARPS,
        **_OPTIONS,
    )
    # Each weight's partials summed in native's order, rounded once to bf16.
    columns, threads = reduce_rows_layout(programs, _HEAD_DIM)
    grad_weights = []
    for partial_PK in partial:
        grad_weight_K = qkv.new_empty(_HEAD_DIM)
        reduce_rows_kernel[(_HEAD_DIM // columns,)](
            partial_PK,
            grad_weight_K,
            programs,
            _HEAD_DIM,
            COLS=columns,
            THREADS=threads,
            num_warps=threads // 32,
            **_OPTIONS,
        )
        grad_weights.append(grad_weight_K)
    return grad_qkv, *grad_weights
