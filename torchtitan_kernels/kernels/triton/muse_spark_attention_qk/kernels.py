# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton kernels for ``muse_spark_attention_qk`` that match its native
reference bit for bit on the validated environment below.

Native (eager) copies the query, key and value heads out of the fused qkv,
runs torch's native CuTe-DSL RMSNorm without a weight (torch._native) on the
query and key heads, scales the query by ``scale_query_by``, then optionally
multiplies it by the position temperature (fp32) and rotates the query and
key by the complex RoPE cache, all as separate elementwise kernels. Its
backward runs those kernels' backwards, the RMSNorm's input gradient and a
concatenation into the qkv layout. These kernels do it in one launch per
direction, in which each program takes a block of heads (rows of H) of one
output (the query, the key or the value) and reads or writes them in the
fused qkv layout, rounding where native's kernels round:

- RMSNorm in the fused kernel's order (``kernels/triton/rmsnorm_order.py``,
  8 bf16 per vector): forward ``normed = bf16(x * rstd)``; backward, the fma
  chain over ``(x * rstd, dy)``, ``mean = div.rn(s, H)``,
  ``dx = bf16(fma(-(x * rstd), mean, dy) * rstd)``.
- Query: ``bf16(normed * scale)``, then with temperature ``bf16(q * temp)``,
  ``temp = max(logf((pos + 1) * (1 / floor_scale)) * query_scale + 1, 1)``
  in fp32, each operation rounded (ATen divides by a scalar as a multiply by
  its fp32 reciprocal).
- RoPE: each ``(x[2i], x[2i + 1])`` pair times the cache's ``(c, d)`` as
  ATen's complex multiply compiles it, ``(fma(a, c, -(b * d)),
  fma(b, c, a * d))`` in fp32, then rounded to bf16; backward the same
  multiply by the conjugate ``(c, -d)``.
- Backward: each elementwise backward rounds to bf16 as autograd casts every
  gradient to its input's dtype: ``bf16(g * temp)``, ``bf16(g * scale)``.

The backward recomputes ``rstd`` from the qkv in the forward's order; for
``H <= 256`` the forward and backward use the same lanes, one vector each.

Validated environment: torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1, NVIDIA GB300 (sm_103), Triton 3.9.0. The norm's order is a property of
torch's native kernels and the compiler they are built with; other torch
builds, cutlass-dsl versions or GPUs can change it.
"""

import torch
import triton
import triton.language as tl

from torchtitan_kernels.kernels.triton.rmsnorm_order import (
    backward_lanes,
    fma_chain,
    forward_lanes,
    row_sum,
    rsqrt_approx_ftz,
)

_VEC = 8  # bf16 elements per 16-byte vector
# Up to 256, the forward and backward lane counts match and each lane holds
# one vector, so the backward recomputes rstd in the forward's order.
_MAX_HEAD_DIM = 256


@triton.jit
def _complex_multiply(x, c, d, BM: tl.constexpr, L: tl.constexpr):
    # (a + b i) * (c + d i) on each (even, odd) pair of x, contracted as
    # ATen's c10::complex multiply compiles: (fma(a, c, -(b * d)),
    # fma(b, c, a * d)); c, d are [BM, L, 4]
    a, b = tl.split(tl.reshape(x, [BM, L, 4, 2]))
    real = tl.fma(a, c, -(b * d))
    imag = tl.fma(b, c, a * d)
    return tl.reshape(tl.join(real, imag), [BM, L, 8])


@triton.jit
def _temperature(positions, floor_scale, query_scale, BM: tl.constexpr):
    # max(log((pos + 1) / floor_scale) * query_scale + 1, 1) in fp32, one
    # rounding per ATen kernel; the division is a multiply by the reciprocal
    inv_floor = tl.math.div_rn(
        tl.full([BM], 1.0, tl.float32), tl.full([BM], floor_scale, tl.float32)
    )
    v = (positions.to(tl.float32) + 1.0) * inv_floor
    v = tl.extra.cuda.libdevice.log(v) * query_scale + 1.0
    return tl.maximum(v, 1.0, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _heads(
    block,
    num_tokens,
    PER_GROUP: tl.constexpr,
    SLOT: tl.constexpr,
    G: tl.constexpr,
    KV: tl.constexpr,
    H: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
):
    # Rows ``block * BM + [0, BM)`` of one output, ``[T, KV * PER_GROUP, H]``
    # (the query, or the key or value): each row's token, its row in the
    # fused qkv (slot ``SLOT + head % PER_GROUP`` of its KV group of G + 2:
    # G queries, the key, the value), and masks. Only the block's first row
    # is decoded in int64.
    HEADS: tl.constexpr = KV * PER_GROUP
    first = block.to(tl.int64) * BM
    first_t = first // HEADS
    head = (first - first_t * HEADS).to(tl.int32) + tl.arange(0, BM)
    t = first_t + head // HEADS
    head = head % HEADS
    rows = first + tl.arange(0, BM)
    qkv_row = (head // PER_GROUP) * (G + 2) + SLOT + head % PER_GROUP
    row_mask = rows < num_tokens * HEADS
    col = (tl.arange(0, L)[:, None] * 8 + tl.arange(0, 8)[None, :])[None, :, :]
    mask = row_mask[:, None, None] & (col < H)
    return t, rows, qkv_row, row_mask, col, mask


@triton.jit
def _cache(
    CACHE,
    POSITIONS,
    t,
    row_mask,
    col,
    mask,
    H: tl.constexpr,
    BM: tl.constexpr,
    L: tl.constexpr,
):
    # Each row's token's cache row as (real, imag), [BM, L, 4] each.
    positions = tl.load(POSITIONS + t, mask=row_mask, other=0)
    cache = tl.load(CACHE + (positions * H)[:, None, None] + col, mask=mask, other=0.0)
    return tl.split(tl.reshape(cache, [BM, L, 4, 2]))


@triton.jit
def _rstd(x, eps, H: tl.constexpr, BM: tl.constexpr, L: tl.constexpr):
    s = fma_chain(x, x, tl.zeros([BM, L], tl.float32), BM, L, 8)
    mean_square = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], H, tl.float32))
    return rsqrt_approx_ftz(mean_square + eps)[:, None, None]


@triton.jit
def _rms_backward(x, dy, eps, H: tl.constexpr, BM: tl.constexpr, L: tl.constexpr):
    rstd = _rstd(x, eps, H, BM, L)
    xh = x * rstd
    s = fma_chain(xh, dy, tl.zeros([BM, L], tl.float32), BM, L, 8)
    mean = tl.math.div_rn(row_sum(s, BM, L), tl.full([BM], H, tl.float32))
    return (tl.fma(-xh, mean[:, None, None], dy) * rstd).to(tl.bfloat16)


@triton.jit
def _forward_kernel(
    QKV,
    POSITIONS,
    CACHE,
    QUERY,
    KEY,
    VALUE,
    num_tokens,
    stride_t,
    scale_query_by,
    eps,
    floor_scale,
    query_scale,
    G: tl.constexpr,
    KV: tl.constexpr,
    H: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    ROPE: tl.constexpr,
    TEMPERATURE: tl.constexpr,
):
    # Programs: the query's row blocks, then the key's, then the value's.
    block = tl.program_id(0)
    num_query_blocks = tl.cdiv(num_tokens * (KV * G), BM)
    num_kv_blocks = tl.cdiv(num_tokens * KV, BM)
    if block < num_query_blocks:
        t, rows, qkv_row, row_mask, col, mask = _heads(
            block, num_tokens, G, 0, G, KV, H, L, BM
        )
        src = QKV + (t * stride_t + qkv_row * H)[:, None, None] + col
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        query = (x * _rstd(x, eps, H, BM, L)).to(tl.bfloat16)
        query = (query.to(tl.float32) * scale_query_by).to(tl.bfloat16)
        if TEMPERATURE:
            positions = tl.load(POSITIONS + t, mask=row_mask, other=0)
            temperature = _temperature(positions, floor_scale, query_scale, BM)
            query = query.to(tl.float32) * temperature[:, None, None]
            query = query.to(tl.bfloat16)
        if ROPE:
            c, d = _cache(CACHE, POSITIONS, t, row_mask, col, mask, H, BM, L)
            query = _complex_multiply(query.to(tl.float32), c, d, BM, L)
            query = query.to(tl.bfloat16)
        tl.store(QUERY + rows[:, None, None] * H + col, query, mask=mask)
    elif block < num_query_blocks + num_kv_blocks:
        t, rows, qkv_row, row_mask, col, mask = _heads(
            block - num_query_blocks, num_tokens, 1, G, G, KV, H, L, BM
        )
        src = QKV + (t * stride_t + qkv_row * H)[:, None, None] + col
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        key = (x * _rstd(x, eps, H, BM, L)).to(tl.bfloat16)
        if ROPE:
            c, d = _cache(CACHE, POSITIONS, t, row_mask, col, mask, H, BM, L)
            key = _complex_multiply(key.to(tl.float32), c, d, BM, L)
            key = key.to(tl.bfloat16)
        tl.store(KEY + rows[:, None, None] * H + col, key, mask=mask)
    else:
        t, rows, qkv_row, row_mask, col, mask = _heads(
            block - num_query_blocks - num_kv_blocks,
            num_tokens,
            1,
            G + 1,
            G,
            KV,
            H,
            L,
            BM,
        )
        src = QKV + (t * stride_t + qkv_row * H)[:, None, None] + col
        value = tl.load(src, mask=mask, other=0.0)
        tl.store(VALUE + rows[:, None, None] * H + col, value, mask=mask)


@triton.jit
def _backward_kernel(
    QKV,
    GRAD_QUERY,
    GRAD_KEY,
    GRAD_VALUE,
    POSITIONS,
    CACHE,
    GRAD_QKV,
    num_tokens,
    stride_t,
    scale_query_by,
    eps,
    floor_scale,
    query_scale,
    G: tl.constexpr,
    KV: tl.constexpr,
    H: tl.constexpr,
    L: tl.constexpr,
    BM: tl.constexpr,
    ROPE: tl.constexpr,
    TEMPERATURE: tl.constexpr,
):
    # Programs as the forward's; GRAD_QKV is contiguous [T, C].
    C: tl.constexpr = KV * (G + 2) * H
    block = tl.program_id(0)
    num_query_blocks = tl.cdiv(num_tokens * (KV * G), BM)
    num_kv_blocks = tl.cdiv(num_tokens * KV, BM)
    if block < num_query_blocks:
        t, rows, qkv_row, row_mask, col, mask = _heads(
            block, num_tokens, G, 0, G, KV, H, L, BM
        )
        src = QKV + (t * stride_t + qkv_row * H)[:, None, None] + col
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(GRAD_QUERY + rows[:, None, None] * H + col, mask=mask, other=0.0)
        dy = dy.to(tl.float32)
        if ROPE:
            c, d = _cache(CACHE, POSITIONS, t, row_mask, col, mask, H, BM, L)
            dy = _complex_multiply(dy, c, -d, BM, L).to(tl.bfloat16).to(tl.float32)
        if TEMPERATURE:
            positions = tl.load(POSITIONS + t, mask=row_mask, other=0)
            temperature = _temperature(positions, floor_scale, query_scale, BM)
            dy = (dy * temperature[:, None, None]).to(tl.bfloat16).to(tl.float32)
        dy = (dy * scale_query_by).to(tl.bfloat16).to(tl.float32)
        grad_x = _rms_backward(x, dy, eps, H, BM, L)
    elif block < num_query_blocks + num_kv_blocks:
        t, rows, qkv_row, row_mask, col, mask = _heads(
            block - num_query_blocks, num_tokens, 1, G, G, KV, H, L, BM
        )
        src = QKV + (t * stride_t + qkv_row * H)[:, None, None] + col
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(GRAD_KEY + rows[:, None, None] * H + col, mask=mask, other=0.0)
        dy = dy.to(tl.float32)
        if ROPE:
            c, d = _cache(CACHE, POSITIONS, t, row_mask, col, mask, H, BM, L)
            dy = _complex_multiply(dy, c, -d, BM, L).to(tl.bfloat16).to(tl.float32)
        grad_x = _rms_backward(x, dy, eps, H, BM, L)
    else:
        t, rows, qkv_row, row_mask, col, mask = _heads(
            block - num_query_blocks - num_kv_blocks,
            num_tokens,
            1,
            G + 1,
            G,
            KV,
            H,
            L,
            BM,
        )
        grad_x = tl.load(
            GRAD_VALUE + rows[:, None, None] * H + col, mask=mask, other=0.0
        )
    tl.store(GRAD_QKV + (t * C + qkv_row * H)[:, None, None] + col, grad_x, mask=mask)


def check_inputs(
    qkv_TC: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor | None,
    *,
    heads_per_kv: int,
    head_dim: int,
) -> None:
    """Raise ValueError for inputs these kernels don't cover."""
    if qkv_TC.dtype != torch.bfloat16 or qkv_TC.dim() != 2 or qkv_TC.stride(1) != 1:
        raise ValueError(
            "triton muse_spark_attention_qk takes bf16 qkv_TC [T, C] with "
            "contiguous rows"
        )
    if head_dim % _VEC or not 0 < head_dim <= _MAX_HEAD_DIM:
        raise ValueError(
            f"head_dim = {head_dim}: needs a multiple of {_VEC} up to {_MAX_HEAD_DIM}"
        )
    num_tokens, channels = qkv_TC.shape
    if num_tokens < 1 or channels % ((heads_per_kv + 2) * head_dim):
        raise ValueError(
            f"qkv_TC {tuple(qkv_TC.shape)}: needs T >= 1 and C a multiple of "
            f"(heads_per_kv + 2) * head_dim"
        )
    if positions_T is not None and (
        positions_T.dtype != torch.int64 or positions_T.shape != (num_tokens,)
    ):
        raise ValueError("expected int64 positions_T [T]")
    if cache_PF is not None:
        if (
            cache_PF.dtype != torch.complex64
            or cache_PF.dim() != 2
            or cache_PF.shape[1] * 2 != head_dim
            or not cache_PF.is_contiguous()
        ):
            raise ValueError("expected a contiguous complex64 cache_PF [P, H / 2]")
        if cache_PF.requires_grad:
            raise ValueError("triton muse_spark_attention_qk takes no cache gradient")


def _launch(lanes: int, lanes_per_program: int, lanes_per_warp: int) -> tuple[int, int]:
    # Launch shape only (the arithmetic order doesn't depend on it): rows per
    # program and warps, tuned at H = 64 on GB300 (forward 32 rows in two
    # warps, backward 32 rows in four).
    bm = max(1, lanes_per_program // lanes)
    return bm, max(1, bm * lanes // lanes_per_warp)


def _scalars(
    floor_scale: float | None, query_scale: float | None
) -> tuple[bool, float, float]:
    # The kernels read the scales only with temperature.
    if floor_scale is None or query_scale is None:
        return False, 1.0, 1.0
    return True, floor_scale, query_scale


def forward(
    qkv_TC: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor | None,
    *,
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
    rows_per_program: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(query_TNH, key_TKH, value_TKH)``; ``positions_T`` is required with
    RoPE or temperature."""
    num_tokens, channels = qkv_TC.shape
    num_kv_heads = channels // ((heads_per_kv + 2) * head_dim)
    kw = dict(device=qkv_TC.device, dtype=qkv_TC.dtype)
    query = torch.empty(num_tokens, num_kv_heads * heads_per_kv, head_dim, **kw)
    key = torch.empty(num_tokens, num_kv_heads, head_dim, **kw)
    value = torch.empty(num_tokens, num_kv_heads, head_dim, **kw)
    temperature, floor_scale, query_scale = _scalars(
        position_temperature_floor_scale, position_temperature_query_scale
    )
    lanes = forward_lanes(head_dim)
    bm, warps = _launch(lanes, 256, 128)
    bm = rows_per_program or bm
    # The query's row blocks, then the key's and the value's.
    num_blocks = triton.cdiv(num_tokens * num_kv_heads * heads_per_kv, bm)
    num_blocks += 2 * triton.cdiv(num_tokens * num_kv_heads, bm)
    _forward_kernel[(num_blocks,)](
        qkv_TC,
        positions_T if positions_T is not None else qkv_TC,
        cache_PF.view(torch.float32) if cache_PF is not None else qkv_TC,
        query,
        key,
        value,
        num_tokens,
        qkv_TC.stride(0),
        scale_query_by,
        norm_eps,
        floor_scale,
        query_scale,
        G=heads_per_kv,
        KV=num_kv_heads,
        H=head_dim,
        L=lanes,
        BM=bm,
        ROPE=cache_PF is not None,
        TEMPERATURE=temperature,
        num_warps=num_warps or warps,
        enable_fp_fusion=False,
    )
    return query, key, value


def backward(
    grad_query_TNH: torch.Tensor,
    grad_key_TKH: torch.Tensor,
    grad_value_TKH: torch.Tensor,
    qkv_TC: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor | None,
    *,
    heads_per_kv: int,
    head_dim: int,
    norm_eps: float,
    scale_query_by: float,
    position_temperature_floor_scale: float | None,
    position_temperature_query_scale: float | None,
    rows_per_program: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """``qkv_TC``'s gradient, ``[T, C]`` contiguous, from contiguous output
    gradients."""
    num_tokens, channels = qkv_TC.shape
    num_kv_heads = channels // ((heads_per_kv + 2) * head_dim)
    grad_qkv = torch.empty(
        num_tokens, channels, device=qkv_TC.device, dtype=qkv_TC.dtype
    )
    temperature, floor_scale, query_scale = _scalars(
        position_temperature_floor_scale, position_temperature_query_scale
    )
    lanes = backward_lanes(head_dim, 2)
    assert lanes == forward_lanes(head_dim), "rstd is recomputed in the forward's order"
    bm, warps = _launch(lanes, 256, 64)
    bm = rows_per_program or bm
    # The query's row blocks, then the key's and the value's.
    num_blocks = triton.cdiv(num_tokens * num_kv_heads * heads_per_kv, bm)
    num_blocks += 2 * triton.cdiv(num_tokens * num_kv_heads, bm)
    _backward_kernel[(num_blocks,)](
        qkv_TC,
        grad_query_TNH,
        grad_key_TKH,
        grad_value_TKH,
        positions_T if positions_T is not None else qkv_TC,
        cache_PF.view(torch.float32) if cache_PF is not None else qkv_TC,
        grad_qkv,
        num_tokens,
        qkv_TC.stride(0),
        scale_query_by,
        norm_eps,
        floor_scale,
        query_scale,
        G=heads_per_kv,
        KV=num_kv_heads,
        H=head_dim,
        L=lanes,
        BM=bm,
        ROPE=cache_PF is not None,
        TEMPERATURE=temperature,
        num_warps=num_warps or warps,
        enable_fp_fusion=False,
    )
    return grad_qkv
