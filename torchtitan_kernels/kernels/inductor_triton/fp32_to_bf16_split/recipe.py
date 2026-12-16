# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.fp32_to_bf16_split import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_fp32_to_bf16_split,
)

REFERENCE = native_fp32_to_bf16_split
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round as CUDA eager does.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}


def stack_dim(num_tokens: int, num_features: int) -> int:
    """The ``dim`` HiMidLoLinear passes: rows if out_features > tokens."""
    return 0 if num_features > num_tokens else 1


def _case(num_tokens: int, num_features: int, num_pieces: int) -> dict:
    return dict(
        num_tokens=num_tokens,
        num_features=num_features,
        num_pieces=num_pieces,
        dim=stack_dim(num_tokens, num_features),
    )


# num_pieces and dim are compile-time constants: one specialization per pair,
# every dim symbolic. Int64-indexed copies where a model's tensors reach 2^31
# elements by 1M tokens, compiled where they do: the LM head's input (rows
# until T > O, columns after), and Kimi K3's router output ([T, 3 * 896] at
# 1M tokens; its input stays below). Sizes are the hints Inductor picks launch
# configs for.
SPECIALIZATIONS = {
    "hi_mid_rows": _case(4096, 50512, 2),
    "hi_mid_columns": _case(32768, 25256, 2),
    "hi_mid_lo_rows": _case(512, 896, 3),
    "hi_mid_lo_columns": _case(4096, 256, 3),
    "hi_mid_rows_int64_indexing": _case(2**14, 2**17, 2),
    "hi_mid_columns_int64_indexing": _case(2**17, 2**14, 2),
    "hi_mid_lo_columns_int64_indexing": _case(2**20, 896, 3),
}


# Every model's case at 4k to 256k tokens, up to 2^31 elements in the output.
TUNE_CASES = [
    _case(t, d["O"], d["P"])
    for d in sorted(MODEL_DIMS.values(), key=lambda d: (d["P"], d["O"]))
    for t in (2**i for i in range(12, 19))
    if d["P"] * t * d["O"] <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, num_features=o, num_pieces=p, dim=dim)
    for t, o in [(2, 3), (129, 64), (1000, 896), (4096, 256), (7, 5000)]
    for p in (2, 3)
    for dim in (0, 1)
]


def make_primals(
    *, num_tokens: int, num_features: int, num_pieces: int, dim: int
) -> list[torch.Tensor | int]:
    """``x_TO``, fp32 ``[T, O]`` contiguous (a gradient of fp32 outputs,
    magnitudes spread over 2^-40 .. 2^-10), ``num_pieces`` and ``dim``."""
    scale_TO = torch.exp2(
        torch.empty(num_tokens, num_features, device="cuda").uniform_(-40, -10)
    )
    x_TO = torch.randn(num_tokens, num_features, device="cuda") * scale_TO
    return [x_TO, num_pieces, dim]
