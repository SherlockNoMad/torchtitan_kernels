# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.limited_swiglu import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_limited_swiglu,
)

REFERENCE = native_limited_swiglu
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division). The cat limits are
# torchtitan's fused_binary_activation options: the backward writes the gate
# and up gradients into their halves of ``[T, 2, F]``, not through a second
# kernel that picks a half per element.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "max_pointwise_cat_inputs": 0,
    "max_complex_pointwise_cat_inputs": 0,
}

# DeepSeek-V4's swiglu_limit in every flavor: the only value models use.
DEEPSEEK_V4_SCALARS = {"limit": 10.0}

# Every dim is symbolic, so one specialization covers every token count and
# hidden dim up to 2^31 - 1 elements per tensor. The int64-indexed copy is
# compiled where the smallest tensor, the ``[T, F]`` output, reaches 2^31
# elements (T = 2^20 at F = 2048), so no tensor keeps int32 indexing guards.
# ``gate_up_T2F`` is w13's output, contiguous.
SPECIALIZATIONS = {
    "bf16"
    + suffix: dict(num_tokens=num_tokens, hidden_dim=2048, scalars=DEEPSEEK_V4_SCALARS)
    for suffix, num_tokens in (("", 4096), ("_int64_indexing", 2**20))
}

# Every model's hidden dim at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    dict(num_tokens=t, hidden_dim=f, scalars=DEEPSEEK_V4_SCALARS)
    for f in sorted({d["F"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * 2 * f <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, hidden_dim=f, scalars=DEEPSEEK_V4_SCALARS)
    for t, f in [
        (2, 64),
        (7, 128),
        (129, 2048),
        (129, 3072),
        (1000, 3072),
        (8192, 2048),
        (5, 40),
        (3, 1000),
    ]
]


def make_primals(*, num_tokens: int, hidden_dim: int) -> list[torch.Tensor]:
    """``gate_up_T2F``, contiguous ``[T, 2, F]`` as w13 returns it, scaled so
    that a few percent of the values are clamped."""
    gate_up_T2F = 5 * torch.randn(
        num_tokens, 2, hidden_dim, device="cuda", dtype=torch.bfloat16
    )
    return [gate_up_T2F.requires_grad_(True)]
