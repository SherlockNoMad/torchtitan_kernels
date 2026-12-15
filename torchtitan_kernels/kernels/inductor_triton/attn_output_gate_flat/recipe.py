# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.attn_output_gate_flat import (
    Backend,
    get_numerics,
    native_attn_output_gate_flat,
)
from torchtitan_kernels.kernels.inductor_triton.decompositions import SIGMOID_BACKWARD

REFERENCE = native_attn_output_gate_flat
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; 2D
# tiling keeps the head-major layout's index math free of division by the
# symbolic head dim.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}
# sigmoid_backward rounded as ATen rounds it.
DECOMPOSITIONS = SIGMOID_BACKWARD

# Every dim is symbolic; one specialization per dtype and out_THV layout. The
# sizes are the hints Inductor picks launch configs for (Kimi K3: 128-wide
# value heads, 12 heads per rank at TP 8).
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=8192, num_heads=12, head_dim=128, dtype=torch.bfloat16),
    "bf16_head_major": dict(
        num_tokens=8192,
        num_heads=12,
        head_dim=128,
        dtype=torch.bfloat16,
        layout="head_major",
    ),
}

VERIFY_CASES = [
    dict(num_tokens=t, num_heads=h, head_dim=v, dtype=torch.bfloat16, layout=layout)
    for t, h, v in [(2, 4, 128), (2048, 4, 128), (1000, 96, 128), (7, 3, 40)]
    for layout in ("token_major", "head_major")
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    layout: str = "token_major",
) -> list[torch.Tensor]:
    """``out_THV`` and ``gate_TD`` as torchtitan's Kimi K3 attention makes them.

    ``out_THV`` is the inner attention output: token-major contiguous, or the
    transpose of a contiguous ``[H, T, V]`` (``layout="head_major"``).
    ``gate_TD`` is a dense projection output.
    """
    if layout == "token_major":
        out_THV = torch.randn(
            num_tokens, num_heads, head_dim, device="cuda", dtype=dtype
        )
    else:
        out_THV = torch.randn(
            num_heads, num_tokens, head_dim, device="cuda", dtype=dtype
        ).transpose(0, 1)
    gate_TD = torch.randn(num_tokens, num_heads * head_dim, device="cuda", dtype=dtype)
    return [out_THV.requires_grad_(True), gate_TD.requires_grad_(True)]
