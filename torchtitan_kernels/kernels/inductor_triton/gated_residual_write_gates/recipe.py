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
    native_gated_residual_write_gates,
)
from torchtitan_kernels.kernels.inductor_triton.decompositions import SIGMOID_BACKWARD

REFERENCE = native_gated_residual_write_gates
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does.
INDUCTOR_CONFIG = {"strict_pointwise": True}
# sigmoid_backward rounded as ATen rounds it.
DECOMPOSITIONS = SIGMOID_BACKWARD

# num_streams is compiled in: one specialization per value.
# TODO: strict_pointwise rounds the reciprocal of a Python-number divisor to
# the tensor's dtype, while eager multiplies by the fp32 reciprocal, so only a
# power-of-two num_streams is bitwise. Fix upstream in Inductor.
SCALARS = ("num_streams",)

# Every dim is symbolic, the stream dim included. The sizes are the hints
# Inductor picks launch configs for (Qwen3.8 Flash Next: 4 streams).
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=16384, num_streams=4, dtype=torch.bfloat16),
}

VERIFY_CASES = [
    dict(num_tokens=t, num_streams=4, dtype=torch.bfloat16)
    for t in (2, 7, 129, 1000, 8192, 16384, 65536)
]


def make_primals(
    *, num_tokens: int, num_streams: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``inject_TS`` as torchtitan's gated residual makes it: a contiguous
    projection output with one logit per stream. (``num_streams`` is a scalar,
    not a primal.)"""
    inject_TS = torch.randn(num_tokens, num_streams, device="cuda", dtype=dtype)
    return [inject_TS.requires_grad_(True)]
