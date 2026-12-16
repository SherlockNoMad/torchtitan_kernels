# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.sparse_indexer_kl import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_sparse_indexer_kl,
)

REFERENCE = native_sparse_indexer_kl
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor compute as CUDA eager does (accurate exp,
# log and division); its sums still add in their own order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}


def _case(num_tokens: int, num_slots: int, mass_weighted: bool = False) -> dict:
    return dict(
        num_tokens=num_tokens,
        num_slots=num_slots,
        mass_weighted=mass_weighted,
        scalars={"mass_weighted": mass_weighted},
    )


# Every dim is symbolic, so one specialization per mass_weighted covers every
# token and slot count up to 2^31 - 1 elements per [T, K] tensor; the
# default (unweighted) KL has an int64-indexed copy for the rest (Kimi K3.1
# reaches 2^31 at 1M tokens). Sizes are DeepSeek-V4 Pro's at 16k tokens,
# the hints Inductor picks the reductions' launch configs for.
SPECIALIZATIONS = {
    "fp32": _case(2**14, 1024),
    "fp32_mass_weighted": _case(2**14, 1024, mass_weighted=True),
    "fp32_int64_indexing": _case(2**20, 2048),
}

# Every model's slots at 4k to 256k tokens, with the default KL.
TUNE_CASES = [
    _case(t, k)
    for k in sorted({d["K"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
]

# Token and slot counts other than the hints, down to 2 x 2.
VERIFY_CASES = [
    _case(t, k, mass_weighted)
    for mass_weighted in (False, True)
    for t, k in [(2, 2), (7, 3), (129, 512), (300, 37), (1000, 2048)]
]


def make_primals(
    *, num_tokens: int, num_slots: int, mass_weighted: bool
) -> list[torch.Tensor | None]:
    """``p_TK``, ``t_TK``, ``logits_TK`` and ``slot_valid_TK`` as
    ``SparseIndexerLoss`` passes them; only the logits take a gradient. The
    unweighted KL doesn't read ``p_TK``: it is None, as the interface passes
    it.

    Usable slots come first (early tokens of a document have fewer), the last
    eighth of the tokens is padding, and the teacher spreads each token's
    attention mass (below 1) over its valid slots, some of which underflow to
    0.
    """
    num_usable_T = torch.randint(num_slots + 1, (num_tokens,), device="cuda")
    num_usable_T[0] = num_slots
    usable_TK = torch.arange(num_slots, device="cuda") < num_usable_T[:, None]
    padding_T = torch.zeros(num_tokens, device="cuda", dtype=torch.bool)
    padding_T[-max(1, num_tokens // 8) :] = True
    logits_TK = (
        torch.randn(num_tokens, num_slots, device="cuda", dtype=torch.bfloat16)
        .float()
        .masked_fill(~usable_TK, -torch.inf)
    )
    slot_valid_TK = torch.isfinite(logits_TK) & ~padding_T[:, None]
    p_TK = torch.rand(num_tokens, num_slots, device="cuda") * slot_valid_TK
    p_TK[torch.rand_like(p_TK) < 1 / 16] = 0.0
    tiny = torch.finfo(torch.float32).tiny
    mass_T1 = torch.rand(num_tokens, 1, device="cuda")
    p_TK = p_TK / p_TK.sum(-1, keepdim=True).clamp_min(tiny) * mass_T1
    t_TK = p_TK / p_TK.sum(dim=-1, keepdim=True).clamp_min(tiny)
    return [
        p_TK if mass_weighted else None,
        t_TK,
        logits_TK.requires_grad_(True),
        slot_valid_TK,
    ]
