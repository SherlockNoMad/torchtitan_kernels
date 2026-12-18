# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.muse_spark_residual import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_muse_spark_residual,
)

REFERENCE = native_muse_spark_residual
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Sums over many elements run as ATen's sum, as native autograd's do
# (generate's ATEN_REDUCTIONS): Inductor writes the summand in one fused
# kernel and the wrapper sums it with aten.sum, which adds in native's order
# at every size. Sums Inductor unrolls (static, at most 8 elements) stay
# Inductor's.
ATEN_REDUCTIONS = (torch.ops.aten.sum.dim_IntList, torch.ops.aten.sum.default)

# Muse Spark 816B-A42B's residual gate config, the only one torchtitan's
# flavors use.
MUSE_SPARK_SCALARS = {"temperature": 0.3, "eps": 1e-3}

# Specializations for the models' D compile it as a constant: with D symbolic,
# Inductor picks a much slower split for the gate gradient's sum over tokens
# (4x at 256k tokens). Their int64-indexed copy is compiled where the [T, D]
# tensors reach 2^31 elements (T = 2^18 at D = 8192). One more, with every dim
# symbolic, runs any other D; it is compiled at a D no model uses, so that its
# own inputs reach it.
_MODEL_D = sorted({d["D"] for d in MODEL_DIMS.values()})
_D_DIMS = [(0, 1), (1, 1), (2, 0)]  # stream_TD's, branch_TD's and gate_D's D
SPECIALIZATIONS = {
    **{
        f"fp32_stream_{d}": dict(num_tokens=4096, dim=d, scalars=MUSE_SPARK_SCALARS)
        for d in _MODEL_D
    },
    **{
        f"fp32_stream_{d}_int64_indexing": dict(
            num_tokens=2**31 // d, dim=d, scalars=MUSE_SPARK_SCALARS
        )
        for d in _MODEL_D
    },
    "fp32_stream": dict(num_tokens=4096, dim=2048, scalars=MUSE_SPARK_SCALARS),
}
SPECIALIZATION_STATIC_DIMS = {
    spec: _D_DIMS for spec in SPECIALIZATIONS if spec != "fp32_stream"
}

# Every model's D at 4k to 256k tokens.
TUNE_CASES = [
    dict(num_tokens=t, dim=d["D"], scalars=MUSE_SPARK_SCALARS)
    for d in MODEL_DIMS.values()
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, dim=d, scalars=MUSE_SPARK_SCALARS)
    for t, d in [(2, 64), (7, 128), (129, 8192), (1000, 1000), (8192, 8192), (5, 40)]
]


def make_primals(*, num_tokens: int, dim: int) -> list[torch.Tensor]:
    """``stream_TD`` (fp32), ``branch_TD`` (bf16) and ``gate_D`` (bf16), as
    the tests make them: gates over the layers' range, some past the clamp."""
    stream_TD = torch.randn(num_tokens, dim, device="cuda")
    branch_TD = torch.randn(num_tokens, dim, device="cuda", dtype=torch.bfloat16)
    target_beta_D = torch.empty(dim, device="cuda").uniform_(0.01, 0.5)
    gate_D = MUSE_SPARK_SCALARS["temperature"] * torch.log(
        target_beta_D / (1.0 - target_beta_D)
    )
    gate_D += 0.1 * torch.randn(dim, device="cuda")
    gate_D[::97] = 2.5  # alpha ** 2 below eps: the clamp binds
    return [
        stream_TD.requires_grad_(True),
        branch_TD.requires_grad_(True),
        gate_D.bfloat16().requires_grad_(True),
    ]
