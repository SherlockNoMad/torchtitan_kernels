# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.gated_residual_mix_activation import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_gated_residual_mix_activation,
)

REFERENCE = native_gated_residual_mix_activation
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division).
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# num_streams, passed positionally, is 4 in every flavor.
NUM_STREAMS = 4

# Every dim is symbolic, so one specialization covers every token count and
# rank. The tensors stay far below 2^31 elements (320 per token), so no
# int64-indexed copy is needed.
SPECIALIZATIONS = {"bf16": dict(num_tokens=4096, rank=320)}

# Every model's rank at 4k to 256k tokens.
TUNE_CASES = [
    dict(num_tokens=t, rank=r)
    for r in sorted({d["R"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, rank=r)
    for t, r in [(2, 2), (7, 3), (129, 256), (1000, 320), (8192, 256), (5, 40)]
]


def make_primals(*, num_tokens: int, rank: int) -> list[torch.Tensor | int]:
    """``down_TR``, contiguous, and ``num_streams``."""
    down_TR = torch.randn(num_tokens, rank, device="cuda", dtype=torch.bfloat16)
    return [down_TR.requires_grad_(True), NUM_STREAMS]
