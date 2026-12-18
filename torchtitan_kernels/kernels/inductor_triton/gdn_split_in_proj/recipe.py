# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.gdn_split_in_proj import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_gdn_split_in_proj,
)

REFERENCE = native_gdn_split_in_proj
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# Copies only, so strict_pointwise changes nothing; kept as for every recipe.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Every model's key and value head dims.
HEAD_DIM = 128


def split_sizes(heads_per_key: int) -> list[int]:
    """``GDN.Config.in_proj_split_sizes``: one key head's q, k, v, z, a, b."""
    value_dim = heads_per_key * HEAD_DIM
    return [HEAD_DIM, HEAD_DIM, value_dim, value_dim, heads_per_key, heads_per_key]


def _case(num_tokens: int, num_key_heads: int, heads_per_key: int) -> dict:
    return dict(
        num_tokens=num_tokens,
        num_key_heads=num_key_heads,
        heads_per_key=heads_per_key,
    )


# Every model's (key heads, value heads per key head).
_MODEL_HEADS = sorted({(d["G"], d["H"] // d["G"]) for d in MODEL_DIMS.values()})

# split_sizes compiles as a constant: specializations per value heads per key
# head R (1, 2, 3, 4, 8). bf16_<R>_heads_per_key pins the 16 key heads of
# TP 1, and bf16_<R>_heads_per_key_tp<N> the key heads of a model's TP N
# shard (projected_TC's channel count static), so the kernels index with
# constant strides and copy each output in one pass. bf16_<R>_heads_per_key_tp
# keeps the key heads symbolic, for any other shard (compiled at 12 key
# heads, which no model's shard has, so no pinned one takes its compile
# case); with them symbolic, Qwen3.8 2.4T-A95B's TP4 shard ran 1.4x
# torch.compile's time. The token count is symbolic in all. Each has an
# int64-indexed copy compiled where gate_THV, the smallest tensor that can
# reach 2^31 elements (at 1M tokens), does; Inductor would otherwise keep
# gate_THV's int32 guard. a_TH and b_TH stay far below 2^31, so their int32
# guards always hold.
_RATIOS = (1, 2, 3, 4, 8)
_KEY_HEADS = 16
_ANY_SHARD_KEY_HEADS = 12
_TP_KEY_HEADS = 8


def _int64_tokens(num_key_heads: int, heads_per_key: int) -> int:
    return -(-(2**31) // (num_key_heads * heads_per_key * HEAD_DIM))


SPECIALIZATIONS = {}
# projected_TC's channel count (the key heads), pinned in all but the _tp ones.
SPECIALIZATION_STATIC_DIMS = {}
_PINNED = [(f"bf16_{r}_heads_per_key", _KEY_HEADS, r) for r in _RATIOS] + [
    (f"bf16_{r}_heads_per_key_tp{_KEY_HEADS // g}", g, r)
    for g, r in _MODEL_HEADS
    if g != _KEY_HEADS
]
_ANY_SHARD = [(f"bf16_{r}_heads_per_key_tp", _ANY_SHARD_KEY_HEADS, r) for r in _RATIOS]
for _name, _g, _r in _PINNED + _ANY_SHARD:
    SPECIALIZATIONS[_name] = _case(4096, _g, _r)
    SPECIALIZATIONS[f"{_name}_int64_indexing"] = _case(_int64_tokens(_g, _r), _g, _r)
    if (_name, _g, _r) in _PINNED:
        SPECIALIZATION_STATIC_DIMS[_name] = ((0, 1),)
        SPECIALIZATION_STATIC_DIMS[f"{_name}_int64_indexing"] = ((0, 1),)

# Every model's heads, and 8 key heads at each R (TP 2), at 4k to 256k tokens,
# up to 2^31 - 1 elements of projected_TC; the int64-indexed specializations
# are tuned at their compile cases.
TUNE_CASES = [
    _case(t, g, r)
    for g, r in sorted(set(_MODEL_HEADS) | {(_TP_KEY_HEADS, r) for r in _RATIOS})
    for t in (2**i for i in range(12, 19))
    if t * g * sum(split_sizes(r)) < 2**31
]

VERIFY_CASES = [
    _case(t, g, r)
    for t, g, r in [
        (2, 16, 1),
        (129, 4, 3),
        (4096, 16, 8),
        (1000, 8, 2),
        (7, 2, 4),
        (65536, 16, 8),
    ]
]


def make_primals(*, num_tokens: int, num_key_heads: int, heads_per_key: int) -> list:
    """``projected_TC``, ``split_sizes`` and ``value_head_dim``, as the op's
    tests make them."""
    sizes = split_sizes(heads_per_key)
    projected_TC = torch.randn(
        num_tokens, num_key_heads * sum(sizes), device="cuda", dtype=torch.bfloat16
    ).requires_grad_(True)
    return [projected_TC, sizes, HEAD_DIM]
