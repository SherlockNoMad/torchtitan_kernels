# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.muse_spark_input_scaled_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_muse_spark_input_scaled_rmsnorm,
)

REFERENCE = native_muse_spark_input_scaled_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions (the mean over D, the weight gradient over rows) still add in
# their own order. The mix-order settings are #67's norm recipe, but at these
# D Inductor fuses no mix-order reduction: the backward's row kernel writes
# the weight gradient's [T, D] product, which a two-pass sum adds over rows.
# deterministic: Inductor picks each reduction's tile by rule from the size
# hints instead of timing several at compile. A specialization and its int64
# copy must sum a row in the same order (a batch's tokens must not change bits
# when it grows into the copy), and timed picks flip between compiles and
# hints; by rule both get the same tiles. It costs up to 6% of the D = 8192
# backward on GB300.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_non_strict_mode": True,
    "deterministic": True,
}

# Both uses in Muse Spark 816B-A42B.
SCALARS = {"gain_center": 1.0, "eps": 1e-8}


def _case(num_tokens: int, dim: int) -> dict:
    return dict(num_tokens=num_tokens, dim=dim, scalars=SCALARS)


# One specialization per D the uses have, with D static (a row's mean over it
# stays in registers) and the rows symbolic, and an int64-indexed copy of
# each, compiled with [T, D] at 2^31 elements (both reach it below 1M rows).
# bf16 has every dim symbolic for any other D, compiled at a D no use has so
# that its own inputs reach it. Sizes are the hints Inductor picks launch
# configs for.
_MODEL_D = sorted({d["D"] for d in MODEL_DIMS.values()})
SPECIALIZATIONS = {
    **{
        f"bf16_{d}{suffix}": _case(t, d)
        for d in _MODEL_D
        for suffix, t in (("", 4096), ("_int64_indexing", 2**31 // d))
    },
    "bf16": _case(4096, 2048),
}
# Pin x_TD's last dim and weight_D's only one.
SPECIALIZATION_STATIC_DIMS = {
    name: [(0, 1), (1, 0)] for name in SPECIALIZATIONS if name != "bf16"
}

# Every use's D at 4k to 256k rows, under 2^31 elements per tensor: tuning
# holds copies of every launch's arguments and outputs.
TUNE_CASES = [
    _case(t, d)
    for d in _MODEL_D
    for t in (2**i for i in range(12, 19))
    if t * d < 2**31
]

VERIFY_CASES = [_case(t, d) for d in _MODEL_D for t in (2, 7, 129, 1000)] + [
    # Dims no use has: the dynamic specialization.
    _case(129, 40),
    _case(5, 24),
]


def make_primals(*, num_tokens: int, dim: int) -> list[torch.Tensor]:
    """``x_TD`` and ``weight_D``, both bf16: FSDP mixed precision hands the
    fp32 weight to forward in bf16. It is stored minus gain_center, and
    zero-initialized; trained ones are small."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    x_TD = torch.randn(num_tokens, dim, **kw)
    weight_D = 0.1 * torch.randn(dim, **kw)
    return [x_TD.requires_grad_(True), weight_D.requires_grad_(True)]
