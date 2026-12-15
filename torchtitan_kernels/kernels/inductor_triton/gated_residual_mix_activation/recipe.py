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
    native_gated_residual_mix_activation,
)

REFERENCE = native_gated_residual_mix_activation
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does.
INDUCTOR_CONFIG = {"strict_pointwise": True}
DECOMPOSITIONS = {}

# num_streams is compiled in: one specialization per value.
# TODO: strict_pointwise rounds the reciprocal of a Python-number divisor to
# the tensor's dtype, while eager multiplies by the fp32 reciprocal, so only a
# power-of-two num_streams is bitwise. Fix upstream in Inductor.
SCALARS = ("num_streams",)

# Every dim is symbolic. The sizes are the hints Inductor picks launch configs
# for (Qwen3.8 Flash Next 125B: 4 streams, mixing rank 320).
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=16384, rank=320, num_streams=4, dtype=torch.bfloat16),
}

VERIFY_CASES = [
    dict(num_tokens=t, rank=r, num_streams=4, dtype=torch.bfloat16)
    for t, r in [(2, 32), (8192, 32), (16384, 320), (1000, 320), (7, 40), (129, 3)]
]


def make_primals(
    *, num_tokens: int, rank: int, num_streams: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``down_TR`` as torchtitan's gated residual makes it: a contiguous
    projection output. (``num_streams`` is a scalar, not a primal.)"""
    down_TR = torch.randn(num_tokens, rank, device="cuda", dtype=dtype)
    return [down_TR.requires_grad_(True)]
