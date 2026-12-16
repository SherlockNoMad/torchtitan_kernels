# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.grouped_offset_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_grouped_offset_rmsnorm,
)

REFERENCE = native_grouped_offset_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions (each group's mean over D, the weight gradient over rows) still
# add in their own order. The mix-order settings are #67's norm recipe, but at
# these C Inductor fuses no mix-order reduction: the weight gradient is a
# column reduction over all rows of its own, next to the backward's row kernel.
# deterministic: Inductor picks each reduction's tile by rule from the size
# hints instead of timing several at compile. A specialization and its int64
# copy must sum a group in the same order (a batch's tokens must not change
# bits when it grows into the copy), and timed picks flip between compiles and
# hints; by rule both get the same tiles.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_non_strict_mode": True,
    "deterministic": True,
}

# Every GroupedOffsetRMSNorm in torchtitan's flavors.
_EPS = 1e-6


def _case(num_tokens: int, dims: dict[str, int]) -> dict:
    return dict(
        num_tokens=num_tokens,
        num_channels=dims["S"] * dims["D"],
        group_size=dims["D"],
        scalars={"group_size": dims["D"], "eps": _EPS},
    )


# group_size is a scalar, so each specialization has one D. One per model,
# with C = S * D static (each group's mean stays in registers) and the tokens
# symbolic, and an int64-indexed copy of each (C pinned too), compiled with
# [T, C] just past 2^31 elements (both models reach it below 1M tokens). Sizes
# are the hints Inductor picks launch configs for.
_DIMS = {f"{d['S']}x{d['D']}": d for d in MODEL_DIMS.values()}
SPECIALIZATIONS = {
    f"bf16_{name}{suffix}": _case(t, d)
    for name, d in _DIMS.items()
    for suffix, t in (
        ("", 4096),
        ("_int64_indexing", 2**31 // (d["S"] * d["D"]) + 1),
    )
}
# Pin x_TC's last dim and weight_C's only one.
SPECIALIZATION_STATIC_DIMS = {name: [(0, 1), (1, 0)] for name in SPECIALIZATIONS}

# Every model at 4k to 256k tokens, up to 2^31 elements: tuning holds copies
# of every launch's arguments and outputs.
TUNE_CASES = [
    _case(t, d)
    for d in _DIMS.values()
    for t in (2**i for i in range(12, 19))
    if t * d["S"] * d["D"] <= 2**31
]

# Token counts other than the hints (C and D are fixed per model).
VERIFY_CASES = [_case(t, d) for d in _DIMS.values() for t in (2, 7, 129, 1000)]


def make_primals(
    *, num_tokens: int, num_channels: int, group_size: int
) -> list[torch.Tensor]:
    """``x_TC``, each stream scaled differently (one RMS over all C channels
    would be wrong), and ``weight_C``, bf16: FSDP mixed precision hands the
    fp32 weight to forward in bf16."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    scale_C = torch.arange(1, num_channels // group_size + 1, **kw)
    x_TC = torch.randn(num_tokens, num_channels, **kw) * scale_C.repeat_interleave(
        group_size
    )
    weight_C = 0.1 * torch.randn(num_channels, **kw)
    return [x_TC.requires_grad_(True), weight_C.requires_grad_(True)]
