# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.gdn_split_projections import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_gdn_split_projections,
)

REFERENCE = native_gdn_split_projections
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# Pure data movement: the config only keeps Inductor's settings uniform with
# the other kernels.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

_MODELS = {
    "h3": MODEL_DIMS["Qwen3.8-Flash-Next 125B-A6B-text"],
    "h2": MODEL_DIMS["Qwen4 35B-A3B"],
}


def _case(num_tokens: int, dims: dict, num_key_heads: int | None = None) -> dict:
    """``dims``' case at ``num_tokens``, with ``num_key_heads`` key heads
    (default: all, TP 1)."""
    return dict(
        num_tokens=num_tokens,
        num_key_heads=num_key_heads or dims["G"],
        heads_per_key=dims["H"] // dims["G"],
        key_head_dim=dims["K"],
        value_head_dim=dims["V"],
    )


# split_sizes and value_head_dim compile as constants: specializations per
# heads-per-key-head ratio (3 in Qwen3.8 Flash Next, 2 in Qwen4). bf16_<name>
# pins the 16 key heads of TP 1, so the kernels index with constant strides
# and copy each output in one pass; bf16_<name>_tp keeps the key heads
# symbolic, for TP shards (compiled at TP 2). T is symbolic in all. Each has
# an int64-indexed copy compiled where gate_THV, the smallest tensor that
# reaches 2^31 elements by 1M tokens, does, so no kernel keeps int32 indexing
# and a guard on it.
def _int64_tokens(dims: dict, num_key_heads: int) -> int:
    return -(-(2**31) // (num_key_heads * dims["H"] // dims["G"] * dims["V"]))


SPECIALIZATIONS = {}
for _name, _dims in _MODELS.items():
    for _suffix, _key_heads in (("", _dims["G"]), ("_tp", _dims["G"] // 2)):
        SPECIALIZATIONS[f"bf16_{_name}{_suffix}"] = _case(4096, _dims, _key_heads)
        SPECIALIZATIONS[f"bf16_{_name}{_suffix}_int64_indexing"] = _case(
            _int64_tokens(_dims, _key_heads), _dims, _key_heads
        )
# Pin both projections' channel counts (the key heads) in the TP 1 ones.
SPECIALIZATION_STATIC_DIMS = {
    name: ((0, 1), (1, 1)) for name in SPECIALIZATIONS if "_tp" not in name
}

# Every model at TP 1 and TP 2, 4k to 256k tokens, up to 2^31 elements per
# tensor.
TUNE_CASES = [
    _case(2**i, dims, dims["G"] // tp)
    for dims in _MODELS.values()
    for tp in (1, 2)
    for i in range(12, 19)
    if 2**i * (2 * dims["G"] * dims["K"] + dims["H"] * dims["V"]) // tp <= 2**31
]

# Short token counts and TP-sharded key heads.
VERIFY_CASES = [
    _case(t, dims, g)
    for dims in _MODELS.values()
    for t, g in ((2, 2), (129, 16), (1000, 4), (8192, 8), (8192, 16))
]


def make_primals(
    *,
    num_tokens: int,
    num_key_heads: int,
    heads_per_key: int,
    key_head_dim: int,
    value_head_dim: int,
) -> list:
    """``projection_TQ`` and ``gates_TZ`` (contiguous GEMM outputs, rows
    grouped by key head), ``split_sizes`` and ``value_head_dim``."""
    value_dim = heads_per_key * value_head_dim
    split_sizes = [key_head_dim, key_head_dim, value_dim, value_dim]
    split_sizes += [heads_per_key, heads_per_key]
    kw = dict(device="cuda", dtype=torch.bfloat16)
    projection_TQ = torch.randn(num_tokens, num_key_heads * sum(split_sizes[:3]), **kw)
    gates_TZ = torch.randn(num_tokens, num_key_heads * sum(split_sizes[3:]), **kw)
    return [
        projection_TQ.requires_grad_(True),
        gates_TZ.requires_grad_(True),
        split_sizes,
        value_head_dim,
    ]
