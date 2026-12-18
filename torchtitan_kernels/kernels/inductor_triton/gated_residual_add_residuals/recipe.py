# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.gated_residual_add_residuals import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_gated_residual_add_residuals,
)

REFERENCE = native_gated_residual_add_residuals
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round as CUDA eager does (the bf16 product
# before the add).
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Sums over many elements run as ATen's sum, as native autograd's do
# (generate's ATEN_REDUCTIONS): Inductor writes the summand in one fused
# kernel and the wrapper sums it with aten.sum, which adds in native's order
# at every size. Sums Inductor unrolls (static, at most 8 elements) stay
# Inductor's.
ATEN_REDUCTIONS = (torch.ops.aten.sum.dim_IntList, torch.ops.aten.sum.default)

# S, write_TS's dim 1, is 4 in every model. Static, update_TD's gradient (a sum
# over S) unrolls into adds in eager's order.
STATIC_DIMS = [(2, 1)]

_MODEL_SHAPES = sorted({(d["S"], d["D"]) for d in MODEL_DIMS.values()})


def _case(num_tokens: int, dim: int, num_streams: int = 4) -> dict:
    return dict(num_tokens=num_tokens, num_streams=num_streams, dim=dim)


# One layout (every tensor contiguous), T and D symbolic. In bf16 D is a
# multiple of 16, as every model's is: with an arbitrary D, the write
# gradient's sum over D can't assume aligned rows and loads them unvectorized
# (2x torch.compile's time). bf16_unaligned runs any other D. Each has an
# int64-indexed copy for [T, C] tensors of 2^31 elements or more (210k tokens
# at C = 10240, 256k at C = 8192); every kernel reads a [T, C] tensor, so the
# copies index in int64 throughout.
SPECIALIZATIONS = {
    "bf16": _case(4096, 2560),
    "bf16_int64_indexing": _case(2**18, 2048),
    "bf16_unaligned": _case(4096, 1032),
    "bf16_unaligned_int64_indexing": _case(2**19, 1032),
}
SPECIALIZATION_MULTIPLE_OF = {
    "bf16": {(0, 1): 16},
    "bf16_int64_indexing": {(0, 1): 16},
}

# Every model's shape at 4k to 256k tokens, up to 2^31 elements per tensor.
TUNE_CASES = [
    _case(2**i, d, s)
    for s, d in _MODEL_SHAPES
    for i in range(12, 19)
    if 2**i * s * d <= 2**31
]

VERIFY_CASES = [
    _case(t, d, s)
    for t, d, s in (
        (2, 2, 4),
        (3, 8, 4),
        (129, 40, 4),
        (2, 2560, 4),
        (1000, 2560, 4),
        (3, 2048, 4),
        (8192, 2048, 4),
    )
]


def make_primals(*, num_tokens: int, num_streams: int, dim: int) -> list:
    """``update_TD``, ``residual_TC``, ``write_TS``, contiguous; all take a
    gradient."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    update_TD = torch.randn(num_tokens, dim, **kw)
    residual_TC = torch.randn(num_tokens, num_streams * dim, **kw)
    # Write gates are 2 * sigmoid(logits), in (0, 2).
    write_TS = 2 * torch.randn(num_tokens, num_streams, **kw).sigmoid()
    return [t.requires_grad_(True) for t in (update_TD, residual_TC, write_TS)]
