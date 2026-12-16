# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.ple_gate import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_ple_gate,
)

REFERENCE = native_ple_gate
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions still add in their own order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# The PLE norms' eps.
_EPS = 1e-6
_SCALARS = {"eps": _EPS}


def _case(num_tokens: int, dims: dict[str, int]) -> dict:
    return dict(
        num_tokens=num_tokens, num_streams=dims["S"], dim=dims["D"], scalars=_SCALARS
    )


# One specialization per model, with the streams and model dim static (the
# op derives S = C // D and D ** -0.5 from them) and the tokens symbolic. Each
# has an int64-indexed copy, compiled with the [T, C] tensors just past 2^31
# elements; there Inductor indexes every kernel over tokens with int64 and
# records no guards, so the copy runs any larger T. Sizes are the hints
# Inductor picks the reductions' launch configs for.
_DIMS = {f"{d['D']}": d for d in MODEL_DIMS.values()}
SPECIALIZATIONS = {
    f"bf16_{name}{suffix}": _case(t, d)
    for name, d in _DIMS.items()
    for suffix, t in (("", 4096), ("_int64_indexing", 2**31 // (d["S"] * d["D"]) + 1))
}
SPECIALIZATION_STATIC_DIMS = {
    name: [(0, 1), (1, 1), (2, 1), (3, 0), (4, 0), (5, 0)] for name in SPECIALIZATIONS
}

# Every model at 4k to 256k tokens, up to 2^31 elements per tensor: tuning
# holds copies of every launch's arguments and outputs.
TUNE_CASES = [
    _case(t, d)
    for d in _DIMS.values()
    for t in (2**i for i in range(12, 19))
    if t * d["S"] * d["D"] <= 2**31
]

# Token counts other than the hints (the dims are static).
VERIFY_CASES = [_case(t, d) for d in _DIMS.values() for t in (2, 7, 129, 1000)]


def make_primals(*, num_tokens: int, num_streams: int, dim: int) -> list[torch.Tensor]:
    """``key_TC``, ``x_TC``, ``value_TD`` and the three norm weights ``[C]``.

    The residual streams are larger than the key; offset norm weights are
    zero-initialized, and trained ones are small.
    """
    channels = num_streams * dim
    kw = dict(device="cuda", dtype=torch.bfloat16)
    key_TC = torch.randn(num_tokens, channels, **kw)
    x_TC = 4 * torch.randn(num_tokens, channels, **kw)
    value_TD = torch.randn(num_tokens, dim, **kw)
    weights_C = [0.1 * torch.randn(channels, **kw) for _ in range(3)]
    return [t.requires_grad_(True) for t in (key_TC, x_TC, value_TD, *weights_C)]
