# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.microbatch_load_balance_local_stats import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_microbatch_load_balance_local_stats,
)

REFERENCE = native_microbatch_load_balance_local_stats
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# No strict_pointwise: the reductions sum in Inductor's own order, so the op
# isn't bitwise with native either way, and Inductor's default math stays
# within the tests' tolerance at torch.compile's speed.
INDUCTOR_CONFIG = {"triton.prefer_nd_tiling": True}

# Each flavor's (top_k, softmax scores), as the op's tests route.
ROUTERS = {
    "DeepSeek-V3 16B": (6, False),
    "DeepSeek-V3 236B": (6, True),
    "DeepSeek-V3 671B": (8, False),
}


def _case(
    num_tokens: int, model: str, padded: bool, num_experts: int | None = None
) -> dict:
    case = dict(num_tokens=num_tokens, model=model, padded=padded)
    if num_experts is not None:
        case["num_experts"] = num_experts
    return case


# padding_mask_T is a tensor or None, a constant, so each pattern has its own
# specializations. Each model's E is compiled static in its own (the rows'
# reductions over E stay in registers), and a dynamic one, compiled at an E no
# model uses, runs any other E. At 256 experts the scores reach 2^31 elements
# only past 8M tokens, so there is no int64-indexed copy. Inductor splits the
# sums over tokens into a number of partial sums it picks from the
# compile-time token count, so each static one also has a copy compiled at
# 256k tokens for 32k tokens and more (listed first: of the fitting
# specializations, the runtime runs the first). Sizes are the hints Inductor
# picks the reductions' launch configs for.
_LARGE_T = 2**15
_PATTERNS = {"fp32_padded": True, "fp32": False}
_MODEL_FOR_E = {d["E"]: model for model, d in reversed(MODEL_DIMS.items())}
SPECIALIZATIONS = {}
# The scores' and the routing map's E dims, pinned in the static ones.
SPECIALIZATION_STATIC_DIMS = {}
# Their token dims (separate symbols: no op relates them).
SPECIALIZATION_MIN_SIZES = {}
for _prefix, _padded in _PATTERNS.items():
    for _e, _model in sorted(_MODEL_FOR_E.items()):
        for _suffix, _tokens in (("_32k_tokens", 2**18), ("", 16384)):
            _name = f"{_prefix}_{_e}_experts{_suffix}"
            SPECIALIZATIONS[_name] = _case(_tokens, _model, _padded)
            SPECIALIZATION_STATIC_DIMS[_name] = ((0, 1), (1, 1))
            if _suffix:
                SPECIALIZATION_MIN_SIZES[_name] = {(0, 0): _LARGE_T, (1, 0): _LARGE_T}
    SPECIALIZATIONS[_prefix] = _case(16384, "DeepSeek-V3 671B", _padded, 96)

# Every model at 4k to 256k tokens, with and without padding.
TUNE_CASES = [
    _case(2**i, model, padded)
    for model in MODEL_DIMS
    for padded in (True, False)
    for i in range(12, 19)
]

VERIFY_CASES = [
    _case(t, model, padded)
    for t, model, padded in [
        (2, "DeepSeek-V3 671B", True),
        (129, "DeepSeek-V3 236B", True),
        (4096, "DeepSeek-V3 16B", False),
        (65536, "DeepSeek-V3 671B", True),
        (1000, "DeepSeek-V3 236B", False),
        (32767, "DeepSeek-V3 16B", True),
        (32768, "DeepSeek-V3 236B", False),
    ]
] + [_case(t, "DeepSeek-V3 16B", padded, 40) for t, padded in ((129, True), (7, False))]


def make_primals(
    *, num_tokens: int, model: str, padded: bool, num_experts: int | None = None
) -> list:
    """``scores_TE``, ``routing_map_TE`` and ``padding_mask_T`` (or None), as
    the op's tests make them: the router's scores, its top-k of the scores
    plus an expert bias, and padding at the end of the microbatch. ``model``
    picks the router; ``num_experts`` overrides its E."""
    num_experts = num_experts or MODEL_DIMS[model]["E"]
    top_k, softmax = ROUTERS[model]
    gate_TE = torch.randn(num_tokens, num_experts, device="cuda")
    scores_TE = (gate_TE.softmax(-1) if softmax else gate_TE.sigmoid()).requires_grad_(
        True
    )
    bias_E = torch.randn(num_experts, device="cuda") / 4
    expert_ids_TK = (scores_TE.detach() + bias_E).topk(top_k, dim=-1).indices
    routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
        -1, expert_ids_TK, True
    )
    padding_mask_T = None
    if padded:
        padding_mask_T = torch.zeros(num_tokens, device="cuda", dtype=torch.bool)
        padding_mask_T[-max(1, num_tokens // 8) :] = True
        routing_map_TE = routing_map_TE & ~padding_mask_T.unsqueeze(-1)
    return [scores_TE, routing_map_TE, padding_mask_T]
