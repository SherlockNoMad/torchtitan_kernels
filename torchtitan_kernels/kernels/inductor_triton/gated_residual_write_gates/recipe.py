# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.gated_residual_write_gates import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_gated_residual_write_gates,
)

REFERENCE = native_gated_residual_write_gates
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division).
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# num_streams, passed positionally, is 4 in every flavor.
NUM_STREAMS = 4

# Every dim is symbolic, so one specialization covers every token count and
# stream count. The tensors stay far below 2^31 elements (4 per token), so no
# int64-indexed copy is needed.
SPECIALIZATIONS = {"bf16": dict(num_tokens=4096, streams=4)}

# Every model's stream count at 4k to 256k tokens.
TUNE_CASES = [
    dict(num_tokens=t, streams=s)
    for s in sorted({d["S"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, streams=s)
    for t, s in [(2, 4), (7, 4), (129, 4), (1000, 4), (8192, 4), (5, 3), (3, 8)]
]


def make_primals(*, num_tokens: int, streams: int) -> list[torch.Tensor | int]:
    """``inject_TS``, contiguous, and ``num_streams``."""
    inject_TS = torch.randn(num_tokens, streams, device="cuda", dtype=torch.bfloat16)
    return [inject_TS.requires_grad_(True), NUM_STREAMS]
