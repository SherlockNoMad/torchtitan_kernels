# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.shared_expert_gate import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_shared_expert_gate,
)

REFERENCE = native_shared_expert_gate
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate sigmoid); the gate gradient's sum over D
# still adds in Inductor's order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

_MODEL_D = sorted({dims["D"] for dims in MODEL_DIMS.values()})
# Rows at which the pinned specializations compile: Inductor picks the
# backward's reduction block by timing at the hint, and the block sets the
# sum order. torch.compile picks a whole row (up to 4096) from 16k to 256k
# tokens, but a 1024-wide block for D = 2048 at 4096 tokens; 131k rows is in
# the first range, and near the int64 copies' hints.
_PINNED_ROWS = 2**17
# A D no model uses, for the fallbacks with D symbolic, so that their own
# cases reach them.
_UNUSED_D = 1000


def _int64_rows(dim: int) -> int:
    """The fewest rows at which [T, dim] reaches 2^31 elements."""
    return -(-(2**31) // dim)


# A specialization per model D, with D pinned, and an int64-indexed copy of
# each, D pinned too, compiled where out_TD reaches 2^31 elements (every model
# D reaches it by 1M tokens). With D symbolic, the backward's row loads have
# no known alignment and its reduction block is one for every D (1024 wide):
# 1.3-1.5x torch.compile's backward time. A copy with D symbolic
# for every D would also sum in another order than the pinned ones, and break
# batch invariance across 2^31 elements. Then one pair with D symbolic, for
# any other D. gate_T1 stays far below 2^31 elements, so its int32 guards
# always hold. Sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {}
for _d in _MODEL_D:
    SPECIALIZATIONS[f"bf16_{_d}"] = dict(num_tokens=_PINNED_ROWS, model_dim=_d)
    SPECIALIZATIONS[f"bf16_{_d}_int64_indexing"] = dict(
        num_tokens=_int64_rows(_d), model_dim=_d
    )
SPECIALIZATIONS["bf16"] = dict(num_tokens=4096, model_dim=_UNUSED_D)
SPECIALIZATIONS["bf16_int64_indexing"] = dict(
    num_tokens=_int64_rows(_UNUSED_D), model_dim=_UNUSED_D
)
# Pin out_TD's D (the gate's size-1 dim is static already).
_DYNAMIC = ("bf16", "bf16_int64_indexing")
SPECIALIZATION_STATIC_DIMS = {
    name: ((1, 1),) for name in SPECIALIZATIONS if name not in _DYNAMIC
}

# Every model's dim at 4k to 256k tokens, up to 2^31 - 1 elements; the
# int64-indexed specializations are tuned at their compile cases.
TUNE_CASES = [
    dict(num_tokens=t, model_dim=d)
    for d in _MODEL_D
    for t in (2**i for i in range(12, 19))
    if t * d < 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, model_dim=d)
    for t, d in [
        (2, 2048),
        (129, 2560),
        (4096, 8192),
        (1000, 3072),
        (7, 40),
        (5, 2),
        (2**18, 8192),
    ]
]


def make_primals(*, num_tokens: int, model_dim: int) -> list[torch.Tensor]:
    """``gate_T1`` and ``out_TD`` as the op's tests make them."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    gate_T1 = torch.randn(num_tokens, 1, **kw).requires_grad_(True)
    out_TD = torch.randn(num_tokens, model_dim, **kw).requires_grad_(True)
    return [gate_T1, out_TD]
