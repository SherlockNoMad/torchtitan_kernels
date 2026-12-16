# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.sparse_indexer_scores import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_sparse_indexer_scores,
)

REFERENCE = native_sparse_indexer_scores
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; its
# sums over heads and slots still add in Inductor's order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# One specialization per head count the models use, with the heads static
# (the sums over them unroll instead of looping) and the tokens and slots
# symbolic. Each covers logits up to 2^31 - 1 elements (32k tokens at 64 x
# 1024 or 32 x 2048), and an int64-indexed copy compiled with the logits at
# 2^31 covers the rest while the [T, K] tensors stay under 2^31 (2M tokens at
# 1024 slots, 1M at 2048). Sizes are the hints Inductor picks the reductions'
# launch configs for.
_HEADS_SLOTS = {64: 1024, 32: 2048}
SPECIALIZATIONS = {
    f"bf16_{h}_heads{suffix}": dict(num_tokens=t, num_heads=h, num_slots=k)
    for h, k in _HEADS_SLOTS.items()
    for suffix, t in (("", 4096), ("_int64_indexing", 2**31 // (h * k)))
}
SPECIALIZATION_STATIC_DIMS = {name: [(0, 1), (1, 1)] for name in SPECIALIZATIONS}

# Every model's heads and slots at 4k to 256k tokens, up to 2^31 logits:
# tuning holds copies of every launch's arguments and outputs.
TUNE_CASES = [
    dict(num_tokens=t, num_heads=h, num_slots=k)
    for h, k in sorted({(d["H"], d["K"]) for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * h * k <= 2**31
]

# Token and slot counts other than the hints, down to 2 tokens and 2 slots.
VERIFY_CASES = [
    dict(num_tokens=t, num_heads=h, num_slots=k)
    for t, h, k in [
        (2, 64, 2),
        (7, 32, 5),
        (129, 64, 512),
        (129, 32, 2048),
        (1000, 64, 100),
        (300, 32, 37),
    ]
]


def make_primals(
    *, num_tokens: int, num_heads: int, num_slots: int
) -> list[torch.Tensor]:
    """``logits_THK``, ``idx_w_TH`` and ``valid_TK`` as the indexer makes them.

    The logits are q . k over a 128-wide indexer head; the weights carry the
    softmax scale and 1 / sqrt(H). Usable slots come first, and early tokens
    of a document have fewer of them.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    logits_THK = torch.randn(num_tokens, num_heads, num_slots, **kw).mul_(8)
    idx_w_TH = torch.randn(num_tokens, num_heads, **kw).mul_((128 * num_heads) ** -0.5)
    num_valid_T = torch.randint(num_slots + 1, (num_tokens,), device="cuda")
    num_valid_T[0] = num_slots
    valid_TK = torch.arange(num_slots, device="cuda") < num_valid_T.unsqueeze(-1)
    return [logits_THK.requires_grad_(True), idx_w_TH.requires_grad_(True), valid_TK]
