# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.swiglu import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_swiglu,
)

# Called with gate_up_T2F alone: native never reads offsets.
REFERENCE = native_swiglu
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division). The cat limits at 0, as in
# torchtitan's region, make the backward write the gate and up gradients into
# their halves of [T, 2, F] from one kernel, instead of a kernel that computes
# both and picks one per element.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "max_pointwise_cat_inputs": 0,
    "max_complex_pointwise_cat_inputs": 0,
}

# Every dim is symbolic, so one specialization covers every token count and
# hidden dim up to 2^31 - 1 elements of gate_up_T2F, and one with int64
# indexing covers the rest. That one is compiled at 2^31 elements of the
# [T, F] output: at 2^31 elements of gate_up_T2F, Inductor still indexes the
# backward's [T, F] gate and up views with int32, guarded to fit. Their sizes
# are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=4096, hidden_dim=8192, dtype=torch.bfloat16),
    "bf16_int64_indexing": dict(
        num_tokens=2**18, hidden_dim=8192, dtype=torch.bfloat16
    ),
}

# Shapes the launch configs are tuned at: every model's hidden dim at 4k to
# 256k tokens, up to 2^31 elements of gate_up_T2F (tuning holds copies of
# every launch's arguments and outputs).
# TODO: add 512k and 1M tokens.
TUNE_CASES = [
    dict(num_tokens=t, hidden_dim=f, dtype=torch.bfloat16)
    for f in sorted({d["F"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * 2 * f <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, hidden_dim=f, dtype=torch.bfloat16)
    for t, f in [
        (2, 2),
        (7, 3),
        (5, 40),
        (129, 768),
        (1000, 1408),
        (2048, 3584),
        (8192, 17408),
        (300, 53248),
    ]
]


def make_primals(
    *, num_tokens: int, hidden_dim: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``gate_up_T2F``, contiguous ``[T, 2, F]`` as ``w13`` returns it."""
    gate_up_T2F = torch.randn(num_tokens, 2, hidden_dim, device="cuda", dtype=dtype)
    return [gate_up_T2F.requires_grad_(True)]
