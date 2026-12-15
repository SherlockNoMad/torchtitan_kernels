# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.mask_padded_routes import (
    Backend,
    get_numerics,
    native_mask_padded_routes,
)

REFERENCE = native_mask_padded_routes
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

INDUCTOR_CONFIG = {"strict_pointwise": True}
DECOMPOSITIONS = {}

# Every dim is symbolic; one specialization per score dtype, plus top-1 routing
# (Inductor compiles a symbolic size as >= 2, so k = 1 is its own). The sizes
# are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    f"{name}{suffix}": dict(num_tokens=16384, top_k=top_k, score_dtype=dtype)
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16))
    for suffix, top_k in (("", 8), ("_k1", 1))
}

VERIFY_CASES = [
    dict(num_tokens=t, top_k=k, score_dtype=dtype)
    for t, k in [(2, 8), (1000, 4), (4096, 1), (7, 22)]
    for dtype in (torch.float32, torch.bfloat16)
]


def make_primals(
    *, num_tokens: int, top_k: int, score_dtype: torch.dtype, num_experts: int = 256
) -> list[torch.Tensor]:
    """int64 top-k expert ids, scores that require grad, and a bool padding mask."""
    ids_TK = torch.randint(0, num_experts, (num_tokens, top_k), device="cuda")
    scores_TK = torch.rand(num_tokens, top_k, device="cuda").to(score_dtype)
    padding_mask_T = torch.rand(num_tokens, device="cuda") < 0.25
    return [ids_TK, scores_TK.requires_grad_(True), padding_mask_T]
