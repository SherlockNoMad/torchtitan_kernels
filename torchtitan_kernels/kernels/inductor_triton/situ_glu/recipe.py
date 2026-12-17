# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.situ_glu import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_situ_glu,
)

REFERENCE = native_situ_glu
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division). The cat limits are
# torchtitan's fused_binary_activation options: the backward writes the gate
# and up gradients into their halves of ``[T, 2, F]``, not through a second
# kernel that picks a half per element.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "max_pointwise_cat_inputs": 0,
    "max_complex_pointwise_cat_inputs": 0,
}

# Every flavor's SiTU-GLU config: the only values models use.
KIMI_SCALARS = {"beta": 4.0, "linear_beta": 25.0}
# torchtitan's unbounded up projection (linear_beta=None): no flavor uses it,
# but the tests cover it.
UNBOUNDED_UP_SCALARS = {"beta": 4.0, "linear_beta": None}

# Every dim is symbolic, so one specialization covers every token count and
# hidden dim up to 2^31 - 1 elements per tensor. The int64-indexed copy is
# compiled where the smallest tensor, the ``[T, F]`` output, reaches 2^31
# elements (T = 2^16 at the dense F = 33792), so no tensor keeps int32
# indexing guards. ``gate_up_T2F`` is w13's output, contiguous.
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=4096, hidden_dim=3072, scalars=KIMI_SCALARS),
    "bf16_int64_indexing": dict(
        num_tokens=2**16, hidden_dim=33792, scalars=KIMI_SCALARS
    ),
    "bf16_unbounded_up": dict(
        num_tokens=4096, hidden_dim=3072, scalars=UNBOUNDED_UP_SCALARS
    ),
}

# Every model's hidden dim at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    dict(num_tokens=t, hidden_dim=f, scalars=KIMI_SCALARS)
    for f in sorted({d["F"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * 2 * f <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, hidden_dim=f, scalars=scalars)
    for t, f in [
        (2, 64),
        (7, 128),
        (129, 2304),
        (129, 33792),
        (1000, 6144),
        (8192, 3072),
        (5, 40),
        (3, 1000),
    ]
    for scalars in (KIMI_SCALARS, UNBOUNDED_UP_SCALARS)
]


def make_primals(*, num_tokens: int, hidden_dim: int) -> list[torch.Tensor]:
    """``gate_up_T2F``, contiguous ``[T, 2, F]`` as w13 returns it, scaled so
    that both tanh bounds matter."""
    gate_up_T2F = 8 * torch.randn(
        num_tokens, 2, hidden_dim, device="cuda", dtype=torch.bfloat16
    )
    return [gate_up_T2F.requires_grad_(True)]
