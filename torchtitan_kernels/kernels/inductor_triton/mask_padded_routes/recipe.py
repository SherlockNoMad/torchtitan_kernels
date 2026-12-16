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
    MODEL_DIMS,
    native_mask_padded_routes,
)

REFERENCE = native_mask_padded_routes
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# No 2D tiling: with top-k <= 16, [T, K] tiles leave most lanes idle.
INDUCTOR_CONFIG = {"strict_pointwise": True}

# Every dim is symbolic, so one specialization per score dtype covers every
# token count and top-k from 2 (the routers score in fp32; bf16 for routers
# that don't). Top-1 routing has its own: a size-1 dim is a constant. Every
# model case is far below 2^31 elements (2^24 at 1M tokens and top-16), so
# there is no int64-indexed copy. Sizes are the hints Inductor picks launch
# configs for.
SPECIALIZATIONS = {
    "fp32": dict(num_tokens=4096, top_k=8, dtype=torch.float32),
    "bf16": dict(num_tokens=4096, top_k=8, dtype=torch.bfloat16),
    "fp32_top_1": dict(num_tokens=4096, top_k=1, dtype=torch.float32),
}

# Every model's top-k at 4k to 256k tokens, with fp32 scores.
TUNE_CASES = [
    dict(num_tokens=t, top_k=k, dtype=torch.float32)
    for k in sorted({d["K"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
]

# Token counts and top-ks other than the hints, down to 2 x 2.
VERIFY_CASES = [
    dict(num_tokens=t, top_k=k, dtype=dtype)
    for dtype in (torch.float32, torch.bfloat16)
    for t, k in [(2, 2), (7, 6), (129, 10), (1000, 16), (5, 22)]
] + [dict(num_tokens=t, top_k=1, dtype=torch.float32) for t in (2, 129)]


def make_primals(
    *, num_tokens: int, top_k: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``topk_expert_ids_TK`` (int64, no gradient), ``topk_scores_TK`` and
    ``padding_mask_T`` (bool, a quarter of the tokens padding)."""
    ids_TK = torch.randint(0, 256, (num_tokens, top_k), device="cuda")
    scores_TK = torch.rand(num_tokens, top_k, device="cuda").to(dtype)
    padding_mask_T = torch.rand(num_tokens, device="cuda") < 0.25
    return [ids_TK, scores_TK.requires_grad_(True), padding_mask_T]
