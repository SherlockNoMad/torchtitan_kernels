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

# torchtitan_recipes' FusedGatedResidual projects [down | inject] in one GEMM
# with its R + S output columns padded to a multiple of 16, and passes down_TR
# as columns :R of that [T, width] projection; with no inject (the last
# mixer), width is R. Contiguous: one specialization, every dim symbolic. The
# slice (row stride symbolic, so any width): one per model with its R pinned,
# and an all-symbolic one, compiled at an R no model uses, for other ranks.
# The tensors stay far below 2^31 elements (336 per token), so no
# int64-indexed copy is needed.
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=4096, rank=320, width=320),
    "bf16_strided_r256": dict(num_tokens=4096, rank=256, width=272),
    "bf16_strided_r320": dict(num_tokens=4096, rank=320, width=336),
    "bf16_strided": dict(num_tokens=4096, rank=288, width=304),
}
SPECIALIZATION_STATIC_DIMS = {
    "bf16_strided_r256": ((0, 1),),
    "bf16_strided_r320": ((0, 1),),
}
# Measured with bench.py (4k to 256k tokens): the slice's backward at R = 256
# is fastest as a 1D kernel (8% less time at 64k tokens than 2D tiles), at
# R = 320 with 2D tiles (5% less at 64k and 256k than 1D).
SPECIALIZATION_INDUCTOR_CONFIG = {
    "bf16_strided_r256": {"triton.prefer_nd_tiling": False},
}


def padded_width(rank: int) -> int:
    """FusedGatedResidual's projection width: ``rank + NUM_STREAMS`` columns
    rounded up to a multiple of 16."""
    return -(-(rank + NUM_STREAMS) // 16) * 16


# Every model's rank at 4k to 256k tokens, both layouts.
TUNE_CASES = [
    dict(num_tokens=t, rank=r, width=w)
    for r in sorted({d["R"] for d in MODEL_DIMS.values()})
    for w in (r, padded_width(r))
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, rank=r, width=w)
    for t, r, w in [
        (2, 2, 2),
        (7, 3, 3),
        (129, 256, 256),
        (1000, 320, 320),
        (8192, 256, 256),
        (5, 40, 40),
        (2, 2, 3),
        (7, 3, 16),
        (129, 256, 272),
        (1000, 320, 336),
        (8192, 256, 272),
        (5, 40, 41),
        (33, 17, 50),
    ]
]


def make_primals(*, num_tokens: int, rank: int, width: int) -> list[torch.Tensor | int]:
    """``down_TR`` (contiguous if ``width`` is ``rank``, else columns ``:rank``
    of a ``[num_tokens, width]`` projection) and ``num_streams``."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    if width == rank:
        down_TR = torch.randn(num_tokens, rank, **kw)
    else:
        down_TR = torch.randn(num_tokens, width, **kw)[:, :rank]
    return [down_TR.requires_grad_(True), NUM_STREAMS]
