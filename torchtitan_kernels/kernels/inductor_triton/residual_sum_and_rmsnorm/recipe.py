# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import math

import torch

from torchtitan_kernels.interfaces.residual_sum_and_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_residual_sum_and_rmsnorm,
)

REFERENCE = native_residual_sum_and_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise: round and compute as eager does. Mix-order reduction, in
# non-strict mode: the backward reads its inputs once, with no guard on the
# row count (the norm recipe pattern of #67). 16 rows per mix-order program,
# the split Inductor picks at 4096 rows, for every specialization: Inductor
# sizes the split by the rows it compiles at alone, and from 64 rows per
# program (2 rows per tile) at D = 16384, or 128 (4 rows per tile) from
# D = 5120, the tile spills and the backward runs 3-100x slower. In a sweep
# of D = 1024-16384 at 16k-1M rows, 16 is within 12% of the best of 8-128
# (24% for D = 8192 at 2^31 elements).
# TODO: provisional; set the split from the split-size measurement (best
# split as a function of D) once it lands in a rule.
# deterministic: Inductor picks each reduction's tile by rule from the size
# hints instead of timing several at compile. A specialization and its int64
# copy must sum a row in the same order (a batch's tokens must not change bits
# when it grows into the copy), and timed picks flip between compiles and
# hints; by rule both get the same tiles.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_non_strict_mode": True,
    "triton.mix_order_reduction_split_size": 16,
    "deterministic": True,
}

# Each model family's ffn_norm eps.
_EPS = {
    "Llama 3": 1e-5,
    "Qwen3": 1e-6,
    "DeepSeek-V3": 1e-6,
    "Kimi K2.7": 1e-5,
    "gpt-oss": 1e-5,
}
_MODEL_EPS_D = sorted(
    {(_EPS[model.rsplit(" ", 1)[0]], dims["D"]) for model, dims in MODEL_DIMS.items()}
)


def _case(num_tokens: int, dim: int, eps: float) -> dict:
    return dict(num_tokens=num_tokens, dim=dim, scalars=dict(eps=eps))


def _name(eps: float, suffix: str) -> str:
    return f"bf16_eps{-round(math.log10(eps))}_{suffix}"


# A D no model uses, for the fallbacks with D symbolic, so that their own
# cases reach them.
_UNUSED_D = 64
_UNUSED_D_INT64 = 8000


def _int64_rows(dim: int) -> int:
    """The fewest rows at which [T, dim] reaches 2^31 elements."""
    return -(-(2**31) // dim)


# eps compiles as a constant. Per eps: a specialization per D the models use,
# with D pinned (a row stays in registers and the index math is constant),
# compiled at 4096 rows, and an int64-indexed copy of each, D pinned too,
# compiled where [T, D] reaches 2^31 elements: one copy with D symbolic for
# every D would reduce in another order than the pinned ones, and break batch
# invariance across the 2^31 boundary. Then one pair with D symbolic, for any
# other D. Sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {}
for _eps, _d in _MODEL_EPS_D:
    SPECIALIZATIONS[_name(_eps, str(_d))] = _case(4096, _d, _eps)
    SPECIALIZATIONS[_name(_eps, f"{_d}_int64_indexing")] = _case(
        _int64_rows(_d), _d, _eps
    )
for _eps in sorted(set(_EPS.values())):
    SPECIALIZATIONS[_name(_eps, "dynamic")] = _case(4096, _UNUSED_D, _eps)
    SPECIALIZATIONS[_name(_eps, "dynamic_int64_indexing")] = _case(
        _int64_rows(_UNUSED_D_INT64), _UNUSED_D_INT64, _eps
    )
# Pin residual_TD's last dim and weight_D's only one.
SPECIALIZATION_STATIC_DIMS = {
    name: ((0, 1), (2, 0)) for name in SPECIALIZATIONS if "dynamic" not in name
}

# Every model's (eps, D) at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    _case(2**i, d, eps)
    for eps, d in _MODEL_EPS_D
    for i in range(12, 19)
    if 2**i * d <= 2**31
]

VERIFY_CASES = [
    _case(t, d, eps)
    for t, d, eps in [
        (2, 64, 1e-5),
        (7, 3, 1e-6),
        (129, 5120, 1e-6),
        (1000, 2880, 1e-5),
        (4096, 2048, 1e-6),
        (300, 100, 1e-5),
    ]
]


def make_primals(*, num_tokens: int, dim: int) -> list[torch.Tensor]:
    """``residual_TD``, ``delta_TD`` and ``weight_D`` (bf16: FSDP mixed
    precision hands the fp32 weight to forward in bf16), contiguous; all take
    a gradient."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    residual_TD = torch.randn(num_tokens, dim, **kw)
    delta_TD = torch.randn(num_tokens, dim, **kw)
    weight_D = 1.0 + 0.1 * torch.randn(dim, **kw)
    return [t.requires_grad_(True) for t in (residual_TD, delta_TD, weight_D)]
