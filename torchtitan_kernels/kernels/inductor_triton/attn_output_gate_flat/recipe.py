# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.attn_output_gate_flat import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_attn_output_gate_flat,
)

REFERENCE = native_attn_output_gate_flat
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division).
# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}

# out_THV layouts torchtitan's attentions produce (see make_primals).
LAYOUTS = ("token_major", "head_major")

# Every dim is symbolic and indexing is int64, so one specialization per
# layout covers every token count, head count and head dim. Their sizes are
# the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    ("bf16" if layout == "token_major" else f"bf16_{layout}"): dict(
        num_tokens=4096,
        num_heads=96,
        head_dim=128,
        dtype=torch.bfloat16,
        layout=layout,
    )
    for layout in LAYOUTS
}

# Shapes the launch configs are tuned at: every model's head shape, in every
# layout, at 4k to 256k tokens up to 2^31 elements (tuning holds copies of
# every launch's arguments and outputs), and just over 2^31 elements, where
# the int64 index math must still be fast.
# TODO: add 256k tokens and up.
TUNE_CASES = [
    dict(
        num_tokens=t,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        layout=layout,
    )
    for h, v in sorted({(d["H"], d["V"]) for d in MODEL_DIMS.values()})
    for layout in LAYOUTS
    for t in [t for t in (2**i for i in range(12, 19)) if t * h * v <= 2**31]
    + [2**31 // (h * v) + 1]
]

VERIFY_CASES = [
    dict(
        num_tokens=t,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        layout=layout,
    )
    for t, h, v in [
        (2, 2, 2),
        (7, 8, 128),
        (129, 3, 40),
        (1000, 96, 128),
        (8192, 96, 128),
        (2048, 4, 64),
    ]
    for layout in LAYOUTS
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    layout: str,
) -> list[torch.Tensor]:
    """``out_THV`` in one of ``LAYOUTS`` and ``gate_TD``, a contiguous
    ``[T, H * V]`` projection output.

    - ``token_major``: ``out_THV`` contiguous (Kimi K3).
    - ``head_major``: ``out_THV`` a ``[H, T, V]`` attention output transposed
      (Kimi K3.1).
    """
    kw = dict(device="cuda", dtype=dtype)
    if layout == "head_major":
        out_THV = torch.randn(num_heads, num_tokens, head_dim, **kw).transpose(0, 1)
    else:
        out_THV = torch.randn(num_tokens, num_heads, head_dim, **kw)
    gate_TD = torch.randn(num_tokens, num_heads * head_dim, **kw)
    # detach: the transposed view becomes a leaf.
    return [t.detach().requires_grad_(True) for t in (out_THV, gate_TD)]
