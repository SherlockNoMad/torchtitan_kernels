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

# torchtitan_recipes' FusedGatedResidual projects [down | inject] in one GEMM
# with its R + S output columns padded to a multiple of 16, and passes
# inject_TS as columns R:R + S of that [T, width] projection. One
# specialization per inject_TS layout: contiguous, every dim symbolic; and
# that slice, its row stride and storage offset symbolic (any rank and
# width), S pinned to every model's 4. The tensors stay far below 2^31
# elements (336 per token), so no int64-indexed copy is needed.
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=4096, streams=4, offset=0, width=4),
    "bf16_strided": dict(num_tokens=4096, streams=4, offset=320, width=336),
}
SPECIALIZATION_STATIC_DIMS = {"bf16_strided": ((0, 1),)}
# 1D kernels over the T * 4 elements: 2D tiles, 4 columns wide, took up to
# 1.3x torch.compile's backward time (bench.py, 4k to 256k tokens); 1D ones
# match it.
SPECIALIZATION_INDUCTOR_CONFIG = {"bf16_strided": {"triton.prefer_nd_tiling": False}}


def padded_width(rank: int, streams: int) -> int:
    """FusedGatedResidual's projection width: ``rank + streams`` columns
    rounded up to a multiple of 16."""
    return -(-(rank + streams) // 16) * 16


# Every model's stream count at 4k to 256k tokens, contiguous and as each
# model's rank slices it.
TUNE_CASES = [
    dict(num_tokens=t, streams=s, offset=o, width=w)
    for s, o, w in sorted(
        {(d["S"], 0, d["S"]) for d in MODEL_DIMS.values()}
        | {(d["S"], d["R"], padded_width(d["R"], d["S"])) for d in MODEL_DIMS.values()}
    )
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, streams=s, offset=o, width=w)
    for t, s, o, w in [
        (2, 4, 0, 4),
        (7, 4, 0, 4),
        (129, 4, 0, 4),
        (1000, 4, 0, 4),
        (8192, 4, 0, 4),
        (5, 3, 0, 3),
        (3, 8, 0, 8),
        (2, 4, 256, 272),
        (129, 4, 256, 272),
        (1000, 4, 320, 336),
        (8192, 4, 320, 336),
        (5, 4, 1, 7),
        (17, 4, 2, 6),
        (3, 4, 5, 21),
    ]
]


def make_primals(
    *, num_tokens: int, streams: int, offset: int, width: int
) -> list[torch.Tensor | int]:
    """``inject_TS`` (contiguous if ``width`` is ``streams``, else columns
    ``offset:offset + streams`` of a ``[num_tokens, width]`` projection) and
    ``num_streams``."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    if width == streams:
        inject_TS = torch.randn(num_tokens, streams, **kw)
    else:
        inject_TS = torch.randn(num_tokens, width, **kw)[:, offset : offset + streams]
    return [inject_TS.requires_grad_(True), NUM_STREAMS]
