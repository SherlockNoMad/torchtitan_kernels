# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.complex_rope import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_complex_rope,
)

REFERENCE = native_complex_rope
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (fp32
# math, bf16 rounding between ops). generate rewrites the complex multiply as
# eager's fp32 FMAs. Inductor keeps its bounds checks on positions_T
# (assert_indirect_indexing), as eager indexing does.
# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}


# torchtitan's cache length: the run's max context length.
_CONTEXT_LENGTH = 4096


def call_site(model: str, rotary_dim: int) -> tuple[int, int | None, bool]:
    """``(query row width, key row width or None, inverse)`` at ``model``'s
    call site (a ``MODEL_DIMS`` key).

    MLA callers rotate the last R columns of wider rows, and pass those views;
    DeepSeek-V4 rotates its attention output (inverse), indexer query and
    compressed keys without a key.
    """
    if model.startswith(("DeepSeek-V3", "Kimi K2.7")):
        return 192, 576, False  # q [T, N, 128 + 64], wkv_a's [T, 512 + 64]
    if model.endswith("attention output"):
        return 512, None, True
    if model.endswith("attention"):
        return 512, 512, False
    if model.endswith("indexer"):
        return 128, None, False
    if model.endswith("compressor"):
        return 512, None, False
    return rotary_dim, rotary_dim, False


def _case(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int | None,
    rotary_dim: int,
    query_width: int,
    key_width: int | None,
    inverse: bool,
    context_length: int = _CONTEXT_LENGTH,
) -> dict[str, object]:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        rotary_dim=rotary_dim,
        query_width=query_width,
        key_width=key_width,
        context_length=context_length,
        scalars={"inverse": inverse},
    )


# (N, K, R, query row width, key row width, inverse) at every model's call
# site; K and the key width are None where the call site passes no key.
_MODEL_SHAPES = sorted(
    {
        (d["N"], d.get("K"), d["R"], *call_site(m, d["R"]))
        for m, d in MODEL_DIMS.items()
    },
    key=str,
)

# Every dim is symbolic (Inductor compiles a symbolic size as >= 2) and
# indexing is int64, so one specialization per layout covers every token
# count, head count, rotary width, row width and cache length, past 2^31
# elements included (tests/test_complex_rope.py checks every model at 1M
# tokens). Their sizes are the hints Inductor picks launch configs for. Calls without positions_T,
# which no model's case makes, have none. DeepSeek-V4's compressor (one head)
# has R compiled as a constant too: with R symbolic, its kernels index each
# pair with divisions by R / 2, and its forward took 1.16x torch.compile's
# time at 64k tokens.
SPECIALIZATIONS = {
    # Whole heads: Llama 3, Muse Glimmer, Muse Spark.
    "bf16": _case(4096, 32, 8, 128, 128, 128, False),
    # One key head (a size-1 dim is a constant): Llama 3 70B at TP8.
    "bf16_one_kv_head": _case(4096, 8, 1, 128, 128, 128, False),
    # The last R columns of each query head's row and of the shared key's
    # row: MLA (DeepSeek-V3, Kimi K2.7), DeepSeek-V4 attention.
    "bf16_rows": _case(4096, 128, 1, 64, 192, 576, False),
    # The last R columns of query rows, no key: DeepSeek-V4 indexer.
    "bf16_query_rows": _case(4096, 64, None, 64, 128, None, False),
    # As bf16_query_rows, inverse: DeepSeek-V4 attention output.
    "bf16_query_rows_inverse": _case(4096, 128, None, 64, 512, None, True),
    # As bf16_query_rows, one head, R = 64 constant (query_TNR's R and
    # cache_PF's R / 2): DeepSeek-V4 compressor.
    "bf16_query_rows_one_head_r64": _case(4096, 1, None, 64, 512, None, False),
    # As bf16_query_rows_one_head_r64 for rotary widths no model uses.
    "bf16_query_rows_one_head": _case(4096, 1, None, 32, 512, None, False),
}
SPECIALIZATION_STATIC_DIMS = {"bf16_query_rows_one_head_r64": [(0, 2), (2, 1)]}

# Shapes the launch configs are tuned at: every model's call site at 4k to
# 256k tokens whose query rows span up to 2^31 elements, plus those whose
# query rows span up to 2^32 and the query itself up to 2^30: views into wider
# rows, past 2^31 elements. generate also tunes each specialization at its own
# sizes.
# TODO: add 512k and 1M tokens.
TUNE_CASES = [
    _case(t, n, k, r, qw, kw, inverse)
    for n, k, r, qw, kw, inverse in _MODEL_SHAPES
    for t in (2**i for i in range(12, 19))
    if t * n * qw <= 2**31 or (t * n * qw <= 2**32 and t * n * r <= 2**30)
]

# Token counts, head counts, rotary widths, row widths and cache lengths other
# than the specializations' hints, in every layout.
VERIFY_CASES = [
    _case(2, 2, 2, 4, 4, 4, False, 2),
    _case(7, 3, 2, 32, 32, 32, False, 100),
    _case(1000, 40, 8, 128, 128, 128, False),
    _case(129, 64, 8, 64, 64, 64, False, 8192),
    _case(5, 4, 2, 96, 96, 96, False, 50),
    _case(129, 6, 1, 128, 128, 128, False),
    _case(5, 3, 1, 32, 32, 32, False, 64),
    _case(129, 16, 1, 64, 192, 576, False),
    _case(1000, 64, 1, 64, 512, 512, False),
    _case(7, 3, 1, 32, 100, 300, False, 64),
    _case(129, 64, None, 64, 128, None, False),
    _case(7, 3, None, 32, 100, None, False, 64),
    _case(129, 64, None, 64, 512, None, True),
    _case(5, 2, None, 16, 40, None, True, 10),
    _case(129, 1, None, 64, 512, None, False),
    _case(7, 1, None, 32, 100, None, False, 64),
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int | None,
    rotary_dim: int,
    query_width: int,
    key_width: int | None,
    context_length: int,
) -> list[torch.Tensor | None]:
    """``query_TNR``, ``key_TKR`` (or None), ``positions_T`` and ``cache_PF``.

    The query and key are the last ``rotary_dim`` columns of rows
    ``query_width`` / ``key_width`` wide (all of them if equal), as
    torchtitan's attentions pass them; positions are random (the kernel
    gathers one cache row per token, in any order). Only the query and key
    take a gradient: positions are int64, and the complex64 cache is a buffer.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    query_TNW = torch.randn(num_tokens, num_heads, query_width, **kw)
    key_TKR = None
    if key_width is not None:
        key_TKW = torch.randn(num_tokens, num_kv_heads, key_width, **kw)
        # detach: the view becomes a leaf.
        key_TKR = key_TKW[..., -rotary_dim:].detach().requires_grad_(True)
    positions_T = torch.randint(0, context_length, (num_tokens,), device="cuda")
    angles_PF = 100 * torch.randn(context_length, rotary_dim // 2, device="cuda")
    cache_PF = torch.polar(torch.ones_like(angles_PF), angles_PF)
    return [
        query_TNW[..., -rotary_dim:].detach().requires_grad_(True),
        key_TKR,
        positions_T,
        cache_PF,
    ]
