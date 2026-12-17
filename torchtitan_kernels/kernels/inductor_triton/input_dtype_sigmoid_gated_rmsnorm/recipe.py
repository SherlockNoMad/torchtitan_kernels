# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.input_dtype_sigmoid_gated_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_input_dtype_sigmoid_gated_rmsnorm,
)

REFERENCE = native_input_dtype_sigmoid_gated_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions (the mean over V, the weight gradient over rows) still add in
# their own order. Mix-order reduction in non-strict mode, as the other norm
# recipes: here the weight gradient sums a bf16-rounded product (the incoming
# gradient times the rounded normalization), which Inductor doesn't fuse into
# the backward's row kernel, so it runs as a two-pass sum. deterministic:
# Inductor picks each reduction's tile by rule from the size hints instead of
# timing several at compile. A specialization and its int64 copy must sum a
# row in the same order (a batch's tokens must not change bits when it grows
# into the copy), and timed picks flip between compiles and hints; by rule
# both get the same tiles.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_non_strict_mode": True,
    "deterministic": True,
}

# GatedDeltaNet's norm in every Qwen3.8 Flash Next and Qwen4 flavor.
SCALARS = {"eps": 1e-6}


def _spec(num_tokens: int, num_heads: int, head_dim: int) -> dict:
    return dict(
        num_tokens=num_tokens, num_heads=num_heads, head_dim=head_dim, scalars=SCALARS
    )


# Every model's V is 128: bf16_128 compiles it static, so a row's reduction
# stays in registers, with an int64-indexed copy (V pinned too) for 2^31
# elements or more (48 heads reach it at 350k tokens, 32 at 512k), compiled
# where every kernel indexes in int64. bf16 has every dim symbolic for any
# other V, compiled at a V no model uses so that its own inputs reach it.
# Sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "bf16_128": _spec(4096, 48, 128),
    "bf16_128_int64_indexing": _spec(2**19, 48, 128),
    "bf16": _spec(4096, 48, 64),
}
# Pin x_THV's and gate_THV's last dim and weight_V's only one.
SPECIALIZATION_STATIC_DIMS = {
    name: ((0, 2), (1, 2), (2, 0)) for name in ("bf16_128", "bf16_128_int64_indexing")
}

# Every model's shape at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    _spec(t, h, v)
    for h, v in sorted({(d["H"], d["V"]) for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * h * v <= 2**31
]

VERIFY_CASES = [
    _spec(t, h, v)
    for t, h, v in [(2, 48, 128), (129, 32, 128), (7, 3, 128), (1000, 2, 128)]
    # Dims no model uses: the dynamic specialization.
    + [(129, 4, 40), (5, 3, 24)]
]


def make_primals(
    *, num_tokens: int, num_heads: int, head_dim: int
) -> list[torch.Tensor]:
    """``x_THV``, ``gate_THV`` (contiguous ``[T, H, V]``) and ``weight_V``, bf16."""
    shape = (num_tokens, num_heads, head_dim)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    x_THV = torch.randn(shape, **kw)
    gate_THV = torch.randn(shape, **kw)
    # FSDP mixed precision hands the fp32 weight to forward in bf16.
    weight_V = 1.0 + 0.1 * torch.randn(head_dim, **kw)
    return [t.requires_grad_(True) for t in (x_THV, gate_THV, weight_V)]
