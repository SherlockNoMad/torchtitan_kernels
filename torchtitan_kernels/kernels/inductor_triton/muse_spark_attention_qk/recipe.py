# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import math

import torch

from torchtitan_kernels.interfaces.muse_spark_attention_qk import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_muse_spark_attention_qk,
)

REFERENCE = native_muse_spark_attention_qk
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (fp32
# math, bf16 rounding between ops). generate rewrites the RoPE's complex
# multiply as eager's fp32 FMAs. Inductor keeps its bounds checks on
# positions_T (assert_indirect_indexing), as eager indexing does.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# torchtitan's cache length: the run's max context length.
_CONTEXT_LENGTH = 4096
NORM_EPS = 1e-5
_SCALE_QUERY_NUMERATOR = 43.7840518911

# Layers: sliding-window layers rotate with RoPE; global layers don't, and
# read no positions. Only the debug flavor's global layers use position
# temperature (floor and query scales), at its dims (N 8, K 4, H 32).
LAYERS = {
    "sliding_window": dict(rope=True, temperature=(None, None)),
    "global": dict(rope=False, temperature=(None, None)),
    "global_with_temperature": dict(rope=False, temperature=(32.0, 0.125)),
}


def scalars(num_heads: int, num_kv_heads: int, head_dim: int, layer: str) -> dict:
    """The keyword arguments a Muse Spark attention layer passes."""
    floor_scale, query_scale = LAYERS[layer]["temperature"]
    return dict(
        heads_per_kv=num_heads // num_kv_heads,
        head_dim=head_dim,
        norm_eps=NORM_EPS,
        scale_query_by=_SCALE_QUERY_NUMERATOR / math.sqrt(head_dim),
        position_temperature_floor_scale=floor_scale,
        position_temperature_query_scale=query_scale,
    )


def _case(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    layer: str,
    context_length: int = _CONTEXT_LENGTH,
) -> dict[str, object]:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layer=layer,
        context_length=context_length,
        scalars=scalars(num_heads, num_kv_heads, head_dim, layer),
    )


# (N, K, H) of every model.
_MODEL_SHAPES = sorted({(d["N"], d["K"], d["H"]) for d in MODEL_DIMS.values()})

# Per layer: a specialization per model qkv width C = (N + 2K) H, compiled
# with C static, plus an int64-indexed copy where that width reaches 2^31
# elements at 1M tokens (816B-A42B at 210k tokens, TP4 at 839k; TP8 never),
# and one with every dim symbolic for any other width below 2^31 elements,
# compiled at a width no model uses so that its own inputs reach it. With C
# symbolic, Inductor writes the backward's head dim as C // (10 * (C // 640)),
# a symbolic reduction size (always 64), and loops over it in blocks of 4 at
# the int64 hint, which made the int64 RoPE backward 2.5x slower than native.
# The heads per KV head and the head dim are scalars, constants of each
# specialization. Sizes are the hints Inductor picks launch configs for.
_WIDTHS = {(n + 2 * k) * h: (n, k, h) for n, k, h in _MODEL_SHAPES}
SPECIALIZATIONS = {}
SPECIALIZATION_STATIC_DIMS = {}  # qkv_TC's width
for _name, _layer in (("bf16_rope", "sliding_window"), ("bf16_global", "global")):
    for _c, (_n, _k, _h) in sorted(_WIDTHS.items(), reverse=True):
        SPECIALIZATIONS[f"{_name}_{_c}"] = _case(4096, _n, _k, _h, _layer)
        SPECIALIZATION_STATIC_DIMS[f"{_name}_{_c}"] = ((0, 1),)
        if _c * 2**20 >= 2**31:
            # At the first power-of-two token count where qkv reaches 2^31.
            _tokens = 2 ** math.ceil(math.log2(2**31 / _c))
            SPECIALIZATIONS[f"{_name}_{_c}_int64_indexing"] = _case(
                _tokens, _n, _k, _h, _layer
            )
            SPECIALIZATION_STATIC_DIMS[f"{_name}_{_c}_int64_indexing"] = ((0, 1),)
    # C = 7680, which no model uses.
    SPECIALIZATIONS[_name] = _case(4096, 96, 12, 64, _layer)
# The debug flavor only.
SPECIALIZATIONS["bf16_global_with_temperature"] = _case(
    4096, 8, 4, 32, "global_with_temperature"
)

# Shapes the launch configs are tuned at: every model's shape on both kinds
# of layer at 4k to 256k tokens, up to qkv of 2^31 elements (tuning holds
# copies of every launch's arguments and outputs). generate also tunes each
# specialization at its own sizes, the only case for the int64 ones.
# TODO: add 512k and 1M tokens.
TUNE_CASES = [
    _case(t, n, k, h, layer)
    for n, k, h in _MODEL_SHAPES
    for layer in ("sliding_window", "global")
    for t in (2**i for i in range(12, 19))
    if t * (n + 2 * k) * h <= 2**31
]

# Token counts, KV head counts and cache lengths other than the
# specializations' hints, on every layer.
VERIFY_CASES = [
    _case(t, k * 8, k, 64, layer, p)
    for t, k, p in [(2, 2, 2), (7, 3, 100), (129, 16, 8192), (1000, 4, 4096)]
    for layer in ("sliding_window", "global")
] + [_case(t, 8, 4, 32, "global_with_temperature") for t in (2, 7, 129, 1000)]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    layer: str,
    context_length: int,
) -> list[torch.Tensor | None]:
    """``qkv_TC``, ``positions_T`` (None where the layer reads none) and
    ``cache_PF`` (None on layers without RoPE).

    Positions are random (the kernel gathers one cache row per token, in any
    order). Only qkv takes a gradient: positions are int64, and the complex64
    cache is a buffer.
    """
    qkv_TC = torch.randn(
        num_tokens,
        (num_heads + 2 * num_kv_heads) * head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    positions_T = cache_PF = None
    if layer != "global":
        positions_T = torch.randint(0, context_length, (num_tokens,), device="cuda")
    if LAYERS[layer]["rope"]:
        angles_PF = 100 * torch.randn(context_length, head_dim // 2, device="cuda")
        cache_PF = torch.polar(torch.ones_like(angles_PF), angles_PF)
    return [qkv_TC.requires_grad_(True), positions_T, cache_PF]
