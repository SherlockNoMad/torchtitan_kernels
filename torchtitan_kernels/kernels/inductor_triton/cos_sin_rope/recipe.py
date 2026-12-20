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
# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width). Each 2D tile's rows find their token by dividing by the head
# count, so the models' head counts are compiled as constants (below): with
# them symbolic, the int64 division costs 7% forward and 9% backward against
# the int32 build at 4k to 256k tokens (geomean; worst 1.23x).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}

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
# can't prove aligned, and load unvectorized. Layouts: whole heads (R = 128
# for Qwen3, 64 for GPT-OSS), the first R = 64 channels of 256-wide heads
# (``partial``, Qwen3.5/3.6/3.8), and that with one key head, as Qwen3.6 and
# Qwen3.8 run at TP2 and TP4 (a size-1 dim is a constant). Each layout has a
# specialization per (heads, key heads) pair its models run, with both
# constant (models with the same pair share it), and one with them symbolic
# for head counts no model runs, compiled at a pair no model runs. Three more
# have every dim symbolic, for widths no model uses: whole heads, partial
# heads, and partial heads with one key head. Token counts, head strides and
# cache lengths stay symbolic, and each runs any size, past 2^31 elements
# included (int64 indexing). Sizes are the hints Inductor picks launch
# configs for.
def _layout(rotary_dim: int, head_dim: int, num_kv_heads: int) -> str:
    if head_dim == rotary_dim:
        return f"bf16_r{rotary_dim}"
    return "bf16_partial_r64" + ("_one_kv_head" if num_kv_heads == 1 else "")


def _static_name(n: int, k: int, r: int, w: int) -> str:
    layout = _layout(r, w, k)
    return f"{layout}_h{n}" + ("" if layout.endswith("one_kv_head") else f"_kv{k}")


# The dynamic-head specializations, at (heads, key heads) no model runs.
_DYNAMIC_HEADS = {
    "bf16_r128": _case(4096, 24, 8, 128, 128),
    "bf16_r64": _case(4096, 32, 8, 64, 64),
    "bf16_partial_r64": _case(4096, 12, 4, 64, 256),
    "bf16_partial_r64_one_kv_head": _case(4096, 12, 1, 64, 256),
}
_STATIC_HEADS = {
    _static_name(n, k, r, w): _case(4096, n, k, r, w)
    for n, k, r, w in sorted(
        _MODEL_SHAPES, key=lambda s: (_layout(s[2], s[3], s[1]), s[0], s[1])
    )
}
SPECIALIZATIONS = {
    **_STATIC_HEADS,
    **_DYNAMIC_HEADS,
    "bf16": _case(4096, 16, 4, 96, 96),
    "bf16_partial": _case(4096, 16, 4, 32, 128),
    "bf16_partial_one_kv_head": _case(4096, 16, 1, 32, 128),
}
# query_TNR's R, key_TKR's R and cache_PC's 2R; for the static-head
# specializations, query_TNR's N and key_TKR's K too.
SPECIALIZATION_STATIC_DIMS = {
    **{name: [(0, 2), (1, 2), (3, 1)] for name in _DYNAMIC_HEADS},
    **{name: [(0, 1), (0, 2), (1, 1), (1, 2), (3, 1)] for name in _STATIC_HEADS},
}
# 1D kernels (no 2D tiling) for the specializations whose models ran no
# slower with them, forward or backward, at any token count from 4k to 256k.
# A 1D kernel finds each element's token by one division by a constant
# (N * R), as torch.compile's static kernels do; 2D tiles of a 64-wide head
# took up to 1.22x torch.compile's time (backward, 6 heads, one key head,
# 256k tokens). The others keep 2D tiles, whose backward ran up to 1.09x
# faster than 1D for Qwen3's 16 heads with 8 key heads (R = 128) and 1.03x
# for 32 heads with 2 key heads.
SPECIALIZATION_INDUCTOR_CONFIG = {
    name: {"triton.prefer_nd_tiling": False}
    for name in (
        "bf16_partial_r64_h8_kv2",
        "bf16_partial_r64_h24_kv4",
        "bf16_partial_r64_h64_kv4",
        "bf16_partial_r64_one_kv_head_h6",
        "bf16_partial_r64_one_kv_head_h8",
        "bf16_r64_h64_kv8",
        "bf16_r128_h32_kv4",
        "bf16_r128_h64_kv4",
        "bf16_r128_h64_kv8",
    )
}

# Shapes the launch configs are tuned at, at 4k to 256k tokens, up to 2^31
# elements per tensor (tuning holds copies of every launch's arguments and
# outputs): every model's shape and each dynamic-head specialization's; and
# Qwen3.8 2.4T-A95B at TP4 at 1M tokens, whose query heads span 2^31 elements.
# TODO: add 512k and 1M tokens for every model.
TUNE_CASES = [
    _case(t, n, k, r, w)
    for n, k, r, w in [
        *_MODEL_SHAPES,
        *(
            (c["num_heads"], c["num_kv_heads"], c["rotary_dim"], c["head_dim"])
            for c in _DYNAMIC_HEADS.values()
        ),
    ]
    for t in (2**i for i in range(12, 19))
    if t * n * r <= 2**31
] + [_case(2**20, 16, 1, 64, 256)]

# Token counts, head counts, rotary widths, head strides and cache lengths
# other than the specializations' hints.
VERIFY_CASES = [
    *(_case(129, n, k, r, w, 300) for n, k, r, w in _MODEL_SHAPES),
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
