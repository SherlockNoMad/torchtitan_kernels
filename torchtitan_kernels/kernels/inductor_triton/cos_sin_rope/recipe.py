# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.cos_sin_rope import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_cos_sin_rope,
)

REFERENCE = native_cos_sin_rope
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops). Inductor keeps its bounds checks on positions_T
# (assert_indirect_indexing), as eager indexing does.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Width of a Qwen3.5/3.6/3.8 attention head, whose first R channels get RoPE
# (``partial_rope``); the other models rotate whole heads (head_dim == R).
_PARTIAL_HEAD_DIM = 256
# torchtitan's cache length: the run's max context length.
_CONTEXT_LENGTH = 4096


def _head_dim(model: str, rotary_dim: int) -> int:
    partial = model.startswith(("Qwen3.5 ", "Qwen3.6 ", "Qwen3.8 "))
    return _PARTIAL_HEAD_DIM if partial else rotary_dim


# (N, K, R, head dim) of every model.
_MODEL_SHAPES = sorted(
    {
        (d["N"], d["K"], d["R"], _head_dim(model, d["R"]))
        for model, d in MODEL_DIMS.items()
    }
)


def _case(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    head_dim: int,
    context_length: int = _CONTEXT_LENGTH,
) -> dict[str, int]:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        rotary_dim=rotary_dim,
        head_dim=head_dim,
        context_length=context_length,
    )


# Every model's rotary width R and its cache's 2R are compiled as constants:
# with them symbolic, the kernels split each head with masks and offsets they
# can't prove aligned, and load unvectorized. Token, head and key-head counts,
# head strides and cache lengths stay symbolic. Layouts: whole heads (R = 128
# for Qwen3, 64 for GPT-OSS), the first R = 64 channels of 256-wide heads
# (``partial``, Qwen3.5/3.6/3.8), and that with one key head, as Qwen3.6 and
# Qwen3.8 run at TP2 and TP4 (a size-1 dim is a constant). Three more have
# every dim symbolic, for widths no model uses: whole heads, partial heads,
# and partial heads with one key head, up to 2^31 - 1 elements. Sizes are the
# hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "bf16_r128": _case(4096, 32, 8, 128, 128),
    "bf16_r64": _case(4096, 64, 8, 64, 64),
    "bf16_partial_r64": _case(4096, 16, 4, 64, 256),
    "bf16_partial_r64_one_kv_head": _case(4096, 16, 1, 64, 256),
    "bf16": _case(4096, 16, 4, 96, 96),
    "bf16_partial": _case(4096, 16, 4, 32, 128),
    "bf16_partial_one_kv_head": _case(4096, 16, 1, 32, 128),
}
_MODEL_WIDTHS = [name for name in SPECIALIZATIONS if "_r" in name]

# An int64-indexed copy of each model width's specialization, for heads
# spanning 2^31 elements or more, compiled where every kernel's index space
# exceeds 2^31 - 1. Each base's int32 guard picks it first below that.
_INT64_INDEXING = {
    "bf16_r128_int64_indexing": _case(2**20, 16, 16, 128, 128),
    "bf16_r64_int64_indexing": _case(2**20, 32, 32, 64, 64),
    "bf16_partial_r64_int64_indexing": _case(2**20, 16, 16, 64, 256),
    # The key spans 2^28 elements here, so it keeps int32 indexing: up to 8M
    # tokens.
    "bf16_partial_r64_one_kv_head_int64_indexing": _case(2**20, 16, 1, 64, 256),
}
SPECIALIZATIONS |= _INT64_INDEXING

# query_TNR's R, key_TKR's R and cache_PC's 2R.
SPECIALIZATION_STATIC_DIMS = {
    name: [(0, 2), (1, 2), (3, 1)] for name in [*_MODEL_WIDTHS, *_INT64_INDEXING]
}

# Shapes the launch configs are tuned at: every model's shape at 4k to 256k
# tokens, up to 2^31 elements per tensor (tuning holds copies of every
# launch's arguments and outputs), and Qwen3.8 2.4T-A95B at TP4 at 1M tokens,
# the smallest model case that runs the one-key-head int64 specialization
# (Inductor's configs for the int64 specializations' backward are 15x slower
# than the tuned ones).
# TODO: add 512k and 1M tokens for every model.
TUNE_CASES = [
    _case(t, n, k, r, w)
    for n, k, r, w in _MODEL_SHAPES
    for t in (2**i for i in range(12, 19))
    if t * n * r <= 2**31
] + [_case(2**20, 16, 1, 64, 256)]

# Token counts, head counts, rotary widths, head strides and cache lengths
# other than the specializations' hints.
VERIFY_CASES = [
    _case(2, 2, 2, 4, 4, 2),
    _case(7, 3, 2, 32, 32, 100),
    _case(1000, 40, 8, 128, 128),
    _case(129, 64, 8, 64, 64, 8192),
    _case(5, 4, 2, 96, 96, 50),
    _case(7, 6, 2, 64, 256, 100),
    _case(1000, 24, 4, 64, 256),
    _case(129, 8, 2, 32, 128, 300),
    _case(3, 2, 2, 16, 48, 10),
    _case(129, 6, 1, 64, 256),
    _case(5, 3, 1, 32, 80, 64),
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    head_dim: int,
    context_length: int,
) -> list[torch.Tensor]:
    """``query_TNR``, ``key_TKR``, ``positions_T`` and ``cache_PC``.

    The query and key are the first ``rotary_dim`` channels of ``head_dim``
    wide heads (all of them if equal), as torchtitan's attentions pass them;
    positions are random (the kernel gathers one cache row per token, in any
    order). Only the query and key take a gradient: positions are int64, and
    the cache is a buffer.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    query_TNW = torch.randn(num_tokens, num_heads, head_dim, **kw)
    key_TKW = torch.randn(num_tokens, num_kv_heads, head_dim, **kw)
    positions_T = torch.randint(0, context_length, (num_tokens,), device="cuda")
    cache_PC = torch.randn(context_length, 2 * rotary_dim, device="cuda")
    # detach: the views become leaves.
    return [
        query_TNW[..., :rotary_dim].detach().requires_grad_(True),
        key_TKW[..., :rotary_dim].detach().requires_grad_(True),
        positions_T,
        cache_PC,
    ]
