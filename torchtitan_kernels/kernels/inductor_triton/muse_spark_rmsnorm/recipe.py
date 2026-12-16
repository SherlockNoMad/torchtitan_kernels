# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.muse_spark_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_muse_spark_rmsnorm,
)

REFERENCE = native_muse_spark_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions (the mean over D, the weight gradient over rows) still add in
# their own order. The mix-order reduction fuses the backward's row reduction
# (the input gradient) with the weight gradient's column partial sums, so the
# backward reads x and the tangent once; non-strict mode fuses at any size,
# without guards on the row count. Each program of the mix-order kernel sums
# 64 rows (XBLOCK = 2 rows at a time) whatever the hint: Inductor would pick
# 128 from an int64 copy's hint (2^18 rows at D = 8192), whose XBLOCK * D tile
# runs out of shared memory and falls back to a 1-warp, unpipelined config
# 20-100x slower; 64 is within about 20% of the best split at every D (256 to
# 8192) and row count on GB300 for bf16 rows. The fp32 use (attention_norm,
# ffn_norm) still falls back at 64: its D = 8192 backward is 14-65x native's.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_non_strict_mode": True,
    "triton.mix_order_reduction_split_size": 64,
}

# Each use's input dtype, whether it has a weight, its gain_center and its eps,
# as torchtitan builds them (and as the op's tests do), by the specialization
# name prefix.
USES = {
    "Muse Spark 816B-A42B tok_embeddings.norm": (
        "bf16_no_weight",
        torch.bfloat16,
        False,
        1.0,
        1e-5,
    ),
    "Muse Spark 816B-A42B attention_norm/ffn_norm": (
        "fp32",
        torch.float32,
        True,
        1.0,
        1e-5,
    ),
    "Muse Spark 816B-A42B post_attention_norm": (
        "bf16_no_weight_eps_1e-8",
        torch.bfloat16,
        False,
        1.0,
        1e-8,
    ),
    "Muse Spark 816B-A42B pre_expert_norm": ("bf16", torch.bfloat16, True, 1.0, 1e-5),
    "Muse Spark 816B-A42B norm": (
        "bf16_gain_center_0",
        torch.bfloat16,
        True,
        0.0,
        1e-5,
    ),
}


def case(num_tokens: int, use: str, dim: int | None = None) -> dict:
    """The case of ``use`` at ``num_tokens`` (and its own D unless ``dim``)."""
    _, _, _, gain_center, eps = USES[use]
    return dict(
        num_tokens=num_tokens,
        use=use,
        dim=MODEL_DIMS[use]["D"] if dim is None else dim,
        scalars={"gain_center": gain_center, "eps": eps},
    )


# The weight (a tensor or None), gain_center and eps compile as constants, so
# each use has its own specializations: two with its D static (a row's
# reduction can stay in registers, and the index math is constant), compiled
# at 2^17 tokens and, int64-indexed, where x_TD and the output reach 2^31
# elements (256k tokens at D=8192, 512k at 4096); and one with every dim
# symbolic for any other D below 2^31 elements, compiled at a D no model uses
# so that its own inputs reach it. The weight and the per-row statistics stay
# far below 2^31, so their int32 guards always hold. Sizes are the hints
# Inductor picks launch configs for. The D-static ones compile at 2^17 tokens
# rather than 4096, nearer their copies' 2^18 and 2^19: Inductor times several
# row-reduction tiles at the hint and keeps the fastest, and a tile other than
# the copy's adds a row in another order, so a token's results would change
# when a batch grows into the copy.
SPECIALIZATIONS = {}
# Pins x_TD's last dim and weight_D's (if any) in the D-specific ones.
SPECIALIZATION_STATIC_DIMS = {}
for _use, (_prefix, _, _has_weight, _, _) in USES.items():
    _dim = MODEL_DIMS[_use]["D"]
    for _spec, _num_tokens in [
        (f"{_prefix}_{_dim}", 2**17),
        (f"{_prefix}_{_dim}_int64_indexing", 2**31 // _dim),
    ]:
        SPECIALIZATIONS[_spec] = case(_num_tokens, _use)
        SPECIALIZATION_STATIC_DIMS[_spec] = ((0, 1), (1, 0))[: 1 + _has_weight]
    SPECIALIZATIONS[_prefix] = case(4096, _use, dim=2048)

# Every use at 4k to 256k tokens, up to 2^31 - 1 elements.
TUNE_CASES = [
    case(t, use)
    for use in USES
    for t in (2**i for i in range(12, 19))
    if t * MODEL_DIMS[use]["D"] < 2**31
]

VERIFY_CASES = [
    case(t, use, dim)
    for use in USES
    for t, dim in [(2, None), (129, None), (1000, None), (7, 40), (300, 3)]
]


def make_primals(*, num_tokens: int, use: str, dim: int) -> list:
    """``x_TD`` and ``weight_D`` (or None), as the op's tests make them. FSDP
    mixed precision hands the fp32 weight to forward in bf16; the effective
    weight, weight + gain_center, starts at one."""
    _, dtype, has_weight, gain_center, _ = USES[use]
    x_TD = torch.randn(num_tokens, dim, device="cuda", dtype=dtype)
    x_TD.requires_grad_(True)
    weight_D = None
    if has_weight:
        weight_D = (1.0 - gain_center) + 0.1 * torch.randn(
            dim, device="cuda", dtype=torch.bfloat16
        )
        weight_D.requires_grad_(True)
    return [x_TD, weight_D]
