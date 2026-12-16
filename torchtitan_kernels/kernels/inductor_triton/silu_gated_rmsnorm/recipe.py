# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.silu_gated_rmsnorm import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_silu_gated_rmsnorm,
)

REFERENCE = native_silu_gated_rmsnorm
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# reductions (the mean over V, the weight gradient over rows) still add in
# their own order. Mix-order reduction fuses the backward's row reduction (the
# input gradients) with the weight gradient's column reduction, so the
# backward reads its inputs once; non-strict mode fuses at any size, where
# Inductor would otherwise guard the row count to decide it.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.mix_order_reduction": True,
    "triton.mix_order_reduction_non_strict_mode": True,
}

# GatedDeltaNet's norm in every Qwen3.5 flavor.
SCALARS = {"eps": 1e-6}


def _spec(num_tokens: int, num_heads: int, head_dim: int) -> dict:
    return dict(
        num_tokens=num_tokens, num_heads=num_heads, head_dim=head_dim, scalars=SCALARS
    )


# Every model's V is 128: bf16_token_minor_x_128 compiles it static, so a
# row's reduction stays in registers, with an int64-indexed copy for 2^31
# elements or more (128 heads reach it at 128k tokens). bf16_token_minor_x
# has every dim symbolic for any other V, compiled at a V no model uses so
# that its own inputs reach it. x is token-minor, as the packed GatedDeltaNet
# kernel returns it. Sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "bf16_token_minor_x_128": _spec(4096, 32, 128),
    "bf16_token_minor_x_128_int64_indexing": _spec(2**17, 128, 128),
    "bf16_token_minor_x": _spec(4096, 32, 64),
}
# Pin x_THV's and gate_THV's last dim and weight_V's only one.
SPECIALIZATION_STATIC_DIMS = {
    name: ((0, 2), (1, 2), (2, 0))
    for name in ("bf16_token_minor_x_128", "bf16_token_minor_x_128_int64_indexing")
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
    for t, h, v in [(2, 16, 128), (129, 48, 128), (7, 3, 128), (1000, 2, 128)]
    # Dims no model uses: the dynamic specialization.
    + [(129, 4, 40), (5, 3, 24)]
]


def make_primals(
    *, num_tokens: int, num_heads: int, head_dim: int
) -> list[torch.Tensor]:
    """``x_THV`` (token-minor: ``[H, V, T]`` storage, as the packed GDN kernel
    returns it), ``gate_THV`` (contiguous) and the fp32 ``weight_V``."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    x_THV = torch.randn(num_heads, head_dim, num_tokens, **kw).permute(2, 0, 1)
    gate_THV = torch.randn(num_tokens, num_heads, head_dim, **kw)
    # preserve_dtype_params keeps the weight in fp32 under FSDP mixed precision.
    weight_V = 1.0 + 0.1 * torch.randn(head_dim, device="cuda")
    return [t.requires_grad_(True) for t in (x_THV, gate_THV, weight_V)]
