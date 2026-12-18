# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.mla_qk import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_mla_qk,
)

REFERENCE = native_mla_qk
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (fp32
# math, bf16 rounding between ops). generate rewrites the complex multiply as
# eager's fp32 FMAs. Inductor keeps its bounds checks on positions_T
# (assert_indirect_indexing), as eager indexing does.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# torchtitan's cache length: the run's max context length.
_CONTEXT_LENGTH = 4096
# wkv_a's output is [T, kv_lora_rank + R]; k_pe_TR is its last R columns.
KV_LORA_RANK = 512


def _case(
    num_tokens: int,
    num_heads: int,
    nope_dim: int,
    rope_dim: int,
    context_length: int = _CONTEXT_LENGTH,
) -> dict[str, int]:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        context_length=context_length,
    )


# (H, N, R) of every model.
_MODEL_SHAPES = sorted({(d["H"], d["N"], d["R"]) for d in MODEL_DIMS.values()})

# Every model's nope and rope widths (N = 128, R = 64) and its cache's R / 2
# are compiled as constants: with them symbolic, the kernels split each head
# with masks and offsets they can't prove aligned, and load unvectorized.
# Token and head counts stay symbolic. An int64-indexed copy covers queries
# of 2^31 elements or more
# (DeepSeek-V3 671B's at 87k tokens), compiled where every kernel's index space
# (down to T * H * R / 2, the rotation's) exceeds 2^31 - 1, so none keeps an
# int32 guard that 1M tokens would fail. One more has every dim symbolic for
# widths no model uses, up to 2^31 - 1 elements. Sizes are the hints Inductor
# picks launch configs for. Calls without positions_T, which no model's case
# makes, have none.
SPECIALIZATIONS = {
    "bf16_n128_r64": _case(4096, 128, 128, 64),
    "bf16_n128_r64_int64_indexing": _case(2**19, 128, 128, 64),
    "bf16": _case(4096, 16, 96, 32),
}
_PINNED = [name for name in SPECIALIZATIONS if name != "bf16"]
# q_THK's K, k_pe_TR's R and cache_PF's R / 2.
SPECIALIZATION_STATIC_DIMS = {name: [(0, 2), (1, 1), (3, 1)] for name in _PINNED}

# Shapes the launch configs are tuned at: every model's shape at 4k to 256k
# tokens, up to queries of 2^32 elements (tuning holds copies of every
# launch's arguments and outputs); those over 2^31 run
# bf16_n128_r64_int64_indexing.
# generate also tunes each specialization at its own sizes.
# TODO: add 512k and 1M tokens.
TUNE_CASES = [
    _case(t, h, n, r)
    for h, n, r in _MODEL_SHAPES
    for t in (2**i for i in range(12, 19))
    if t * h * (n + r) <= 2**32
]

# Token counts, head counts, nope and rope widths and cache lengths other than
# the specializations' hints.
VERIFY_CASES = [
    _case(2, 2, 2, 4, 2),
    _case(7, 3, 32, 32, 100),
    _case(129, 16, 128, 64),
    _case(1000, 64, 128, 64),
    _case(129, 128, 128, 64, 8192),
    _case(5, 4, 96, 32, 50),
    _case(3, 2, 8, 16, 10),
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    nope_dim: int,
    rope_dim: int,
    context_length: int,
) -> list[torch.Tensor]:
    """``q_THK``, ``k_pe_TR``, ``positions_T`` and ``cache_PF``.

    The query is contiguous, as wq_b's output viewed per head; the rope key is
    the last ``rope_dim`` columns of wkv_a's ``[T, KV_LORA_RANK + R]`` output.
    Positions are random (the kernel gathers one cache row per token, in any
    order). Only the query and key take a gradient: positions are int64, and
    the complex64 cache is a buffer.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    q_THK = torch.randn(num_tokens, num_heads, nope_dim + rope_dim, **kw)
    kv_TC = torch.randn(num_tokens, KV_LORA_RANK + rope_dim, **kw)
    positions_T = torch.randint(0, context_length, (num_tokens,), device="cuda")
    angles_PF = 100 * torch.randn(context_length, rope_dim // 2, device="cuda")
    cache_PF = torch.polar(torch.ones_like(angles_PF), angles_PF)
    return [
        q_THK.requires_grad_(True),
        # detach: the view becomes a leaf.
        kv_TC[:, KV_LORA_RANK:].detach().requires_grad_(True),
        positions_T,
        cache_PF,
    ]
