# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.offset_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_offset_rmsnorm,
)

REFERENCE = native_offset_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions (the mean over D, the weight gradient over rows) still add in
# their own order. Mix-order reduction fuses the backward's row reduction (the
# input gradient) with the weight gradient's column reduction, so the backward
# reads its inputs once; non-strict mode fuses at any size, where Inductor
# would otherwise guard the row count (T >= 4096) to decide it. Each program
# of the mix-order kernel sums 64 rows (XBLOCK = 2 rows at a time, 4 for
# D <= 512) whatever the hint: Inductor would pick 128 from an int64 copy's
# hint (2^18 rows and more), whose XBLOCK * D tile runs out of shared memory
# at D = 5120 and 8192 and falls back to a 1-warp, unpipelined config 20-100x
# slower; 64 is within about 20% of the best split at every D (256 to 8192)
# and row count on GB300. deterministic: Inductor picks each reduction's tile
# by rule from the size hints instead of timing several at compile. A
# specialization and its int64 copy must sum a row in the same order (a
# batch's tokens must not change bits when it grows into the copy), and timed
# picks flip between compiles and hints; by rule both get the same tiles. No
# 2D tiling: it keeps the strided query layouts' row reductions from being
# persistent.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_non_strict_mode": True,
    "triton.mix_order_reduction_split_size": 64,
    "deterministic": True,
}

# Every OffsetRMSNorm in torchtitan's flavors.
SCALARS = {"eps": 1e-6}

# Input layouts torchtitan's norms pass (see make_primals).
LAYOUTS = ("flat", "heads", "gated_query", "indexer_query")


def layout(use: str) -> str:
    """The layout ``MODEL_DIMS[use]`` passes."""
    if use.endswith("indexer.q_layernorm"):
        return "indexer_query"
    if use.startswith(("Qwen3.5 ", "Qwen3.6 ", "Qwen3.8 ")) and use.endswith(" q_norm"):
        return "gated_query"
    return "heads" if "H" in MODEL_DIMS[use] else "flat"


# Each layout has a specialization per D the models use, compiled with D
# static (a row's reduction can stay in registers, and the index math is
# constant), and one with every dim symbolic for any other D, compiled at a D
# no model uses so that its own inputs reach it. A size of 1 (one head per
# rank under TP) is compiled static by Dynamo. Each D that reaches 2^31
# elements at 1M tokens gets an int64-indexed copy with the same D pinned,
# compiled where its input reaches 2^31 elements. Sizes are the hints Inductor
# picks launch configs for.
def _spec(num_tokens: int, num_heads: int | None, dim: int, layout: str) -> dict:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        dim=dim,
        layout=layout,
        scalars=SCALARS,
    )


_MODEL_D = {
    lay: sorted({dims["D"] for use, dims in MODEL_DIMS.items() if layout(use) == lay})
    for lay in LAYOUTS
}
_HEADS = {"flat": None, "heads": 4, "gated_query": 16, "indexer_query": 4}
# Flat Ds whose [T, D] input reaches 2^31 elements at 1M tokens.
_INT64_FLAT_D = [d for d in _MODEL_D["flat"] if 2**20 * d >= 2**31]
SPECIALIZATIONS = {
    **{
        f"bf16_{lay}_{d}": _spec(4096, _HEADS[lay], d, lay)
        for lay in LAYOUTS
        for d in _MODEL_D[lay]
    },
    "bf16_one_head_256": _spec(4096, 1, 256, "heads"),
    **{f"bf16_{lay}": _spec(4096, _HEADS[lay], 64, lay) for lay in LAYOUTS},
    **{
        f"bf16_flat_{d}_int64_indexing": _spec(-(-(2**31) // d), None, d, "flat")
        for d in _INT64_FLAT_D
    },
    "bf16_heads_256_int64_indexing": _spec(2**19, 16, 256, "heads"),
    "bf16_gated_query_256_int64_indexing": _spec(2**19, 16, 256, "gated_query"),
}
# Pin x_TD's last dim and weight_D's only one.
SPECIALIZATION_STATIC_DIMS = {
    name: ((0, 1 if spec["num_heads"] is None else 2), (1, 0))
    for name, spec in SPECIALIZATIONS.items()
    if name.split("_int64")[0].split("_")[-1].isdigit()
}


def _elements(num_tokens: int, num_heads: int | None, dim: int) -> int:
    return num_tokens * (num_heads or 1) * dim


# Every use's shape at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    dict(num_tokens=t, num_heads=h, dim=d, layout=lay, scalars=SCALARS)
    for lay, h, d in sorted(
        {(layout(use), dims.get("H"), dims["D"]) for use, dims in MODEL_DIMS.items()},
        key=str,
    )
    for t in (2**i for i in range(12, 19))
    if _elements(t, h, d) <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, num_heads=h, dim=d, layout=lay, scalars=SCALARS)
    for t, h, d, lay in [
        (2, None, 64, "flat"),
        (129, None, 5120, "flat"),
        (7, None, 3, "flat"),
        (1000, None, 128, "flat"),
        (1000, 3, 256, "heads"),
        (129, 1, 256, "heads"),
        (2, 64, 256, "gated_query"),
        (129, 5, 256, "gated_query"),
        (300, 4, 128, "indexer_query"),
        (5, 3, 128, "indexer_query"),
        # Dims no model uses: the dynamic specializations.
        (1000, 3, 40, "heads"),
        (129, 5, 40, "gated_query"),
        (5, 3, 24, "indexer_query"),
    ]
]


def make_primals(
    *, num_tokens: int, num_heads: int | None, dim: int, layout: str
) -> list[torch.Tensor]:
    """``x_TD`` in one of ``LAYOUTS`` and ``weight_D``, bf16.

    - ``flat``: ``[T, D]`` contiguous (the decoder norms, the indexer's keys).
    - ``heads``: ``[T, H, D]`` contiguous (k_norm, Qwen4's q_norm).
    - ``gated_query``: the query half of the ``[T, H, 2D]`` query/gate
      projection (Qwen3.5/3.6/3.8 q_norm).
    - ``indexer_query``: the query columns of the indexer's
      ``[T, (H + 1) D]`` query/key projection, as ``[T, H, D]``.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    if layout == "gated_query":
        x_TD = torch.randn(num_tokens, num_heads, 2 * dim, **kw)[..., :dim]
    elif layout == "indexer_query":
        x_TD = torch.randn(num_tokens, (num_heads + 1) * dim, **kw)
        x_TD = x_TD[:, : num_heads * dim].unflatten(-1, (num_heads, dim))
    else:
        heads = () if num_heads is None else (num_heads,)
        x_TD = torch.randn(num_tokens, *heads, dim, **kw)
    # FSDP mixed precision hands the fp32 weight to forward in bf16.
    weight_D = 0.1 * torch.randn(dim, **kw)
    # detach: views of a projection become leaves.
    return [t.detach().requires_grad_(True) for t in (x_TD, weight_D)]
