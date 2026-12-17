# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import math

import torch

from torchtitan_kernels.interfaces.residual_sum_and_offset_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_residual_sum_and_offset_rmsnorm,
)

REFERENCE = native_residual_sum_and_offset_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions (the mean over D, the weight gradient over rows) still add in
# their own order. Mix-order reduction fuses the backward's row reduction (the
# input gradient) with the weight gradient's column reduction, so the backward
# reads its inputs once; non-strict mode fuses at any size, where Inductor
# would otherwise guard the row count to decide it.
# 16 rows per mix-order program, the split Inductor picks at 4096 rows: at the
# int64 copies' hints it picks 128 (4 rows per tile), which from D = 5120 runs
# out of shared memory and falls back to 1 warp with thousands of spilled
# registers (the offset norm's backward at 256k x 8192, compiled at that
# hint: 72 ms, against 2.5 ms with 16). In a sweep of D = 1024-8192 at 16k-1M
# rows, 16 is within 12% of the best of 8-128 (24% for D = 8192 at 2^31
# elements).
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

# Every Qwen3.5 ffn_norm.
SCALARS = {"eps": 1e-6}


def _spec(num_tokens: int, dim: int) -> dict:
    return dict(num_tokens=num_tokens, dim=dim, scalars=SCALARS)


_MODEL_D = sorted({dims["D"] for dims in MODEL_DIMS.values()})

# A specialization per D the models use, compiled with D static (a row's
# reduction can stay in registers, the backward fuses its row and column
# reductions, and the index math is constant), with an int64-indexed copy,
# also with D static, for each D whose [T, D] reaches 2^31 elements at 1M
# tokens (from D=2048), compiled at the first power-of-two token count where
# it does. Each D keeps one reduction schedule at every token count, so
# outputs and input gradients stay batch invariant. One more has every dim
# symbolic for any other D below 2^31 elements, compiled at a D no model uses
# so that its own inputs reach it. Sizes are the hints Inductor picks launch
# configs for; the pinned ones compile at 4096 tokens. With timed picks, the
# forward's reduction block (which sets the sum order) differed between a D's
# two copies at either hint: D = 8192 at 4096 tokens (512 against 8192), and
# D = 5120 at 131k tokens (8192 against 4096).
SPECIALIZATIONS = {}
for _d in _MODEL_D:
    SPECIALIZATIONS[f"bf16_{_d}"] = _spec(4096, _d)
    if _d * 2**20 >= 2**31:
        _tokens = 2 ** math.ceil(math.log2(2**31 / _d))
        SPECIALIZATIONS[f"bf16_{_d}_int64_indexing"] = _spec(_tokens, _d)
SPECIALIZATIONS["bf16"] = _spec(4096, 64)
# Pin residual_TD's, delta_TD's and weight_D's D.
SPECIALIZATION_STATIC_DIMS = {
    name: ((0, 1), (1, 1), (2, 0)) for name in SPECIALIZATIONS if name != "bf16"
}

# Every model's D at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    _spec(t, d)
    for d in _MODEL_D
    for t in (2**i for i in range(12, 19))
    if t * d <= 2**31
]

VERIFY_CASES = [
    _spec(t, d)
    for t, d in [(2, 1024), (129, 5120), (7, 2048), (1000, 8192), (300, 2560)]
    # Dims no model uses: the dynamic specialization.
    + [(1000, 40), (5, 3), (129, 6144)]
]


def make_primals(*, num_tokens: int, dim: int) -> list[torch.Tensor]:
    """``residual_TD``, ``delta_TD`` (contiguous ``[T, D]``) and ``weight_D``, bf16."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    residual_TD = torch.randn(num_tokens, dim, **kw)
    delta_TD = torch.randn(num_tokens, dim, **kw)
    # FSDP mixed precision hands the fp32 weight to forward in bf16.
    weight_D = 0.1 * torch.randn(dim, **kw)
    return [t.requires_grad_(True) for t in (residual_TD, delta_TD, weight_D)]
