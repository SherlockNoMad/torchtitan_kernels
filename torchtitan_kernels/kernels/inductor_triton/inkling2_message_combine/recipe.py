# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.inkling2_message_combine import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_inkling2_message_combine,
)

REFERENCE = native_inkling2_message_combine
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (each
# fp32 op rounded, libdevice's tanh); generate computes tanh's backward with
# eager's fma. 2D tiling indexes the strided x_TD and message_TD rows without
# dividing by D. avoid_32bit_indexing_guards indexes with int64 wherever a
# size can't be proven to fit in int32, so each specialization runs every
# size (AGENTS.md, index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}

# Every dim and row stride is symbolic. message_TD is a slice of the
# [T, 4, D] message mix; one specialization per x_TD layout: a slice of a
# full-attention layer's [T, 3, D] mix (its row stride a symbol other than
# D), or contiguous (the MLP's and the sliding-window layers'). Their sizes
# are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "fp32": dict(num_tokens=4096, dim=2304, num_queries=3, query=1, slot=1),
    "fp32_contiguous_x": dict(
        num_tokens=4096, dim=2304, num_queries=1, query=0, slot=3
    ),
}

# Every model's dim at 4k to 256k tokens, both x_TD layouts.
TUNE_CASES = [
    dict(num_tokens=t, dim=d["D"], num_queries=q, query=q // 2, slot=3)
    for d in MODEL_DIMS.values()
    for q in (1, 3)
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, dim=d, num_queries=q, query=query, slot=slot)
    for t, d, q, query, slot in [
        (2, 2304, 1, 0, 3),
        (3, 2304, 3, 2, 0),
        (129, 2304, 3, 1, 2),
        (1000, 2304, 1, 0, 1),
        (8192, 2304, 3, 0, 3),
        (5, 64, 1, 0, 3),
        (17, 520, 3, 1, 2),
        (7, 2, 1, 0, 0),
    ]
]


def with_special_values(x: torch.Tensor) -> torch.Tensor:
    """``x`` with signed zeros, subnormals and values where tanh rounds to
    +-1 sprinkled in."""
    special = torch.tensor(
        [0.0, -0.0, 1e-40, -1e-40, 1e-30, -3e-39, 9.5, -12.0], device=x.device
    )
    pick = torch.rand_like(x) < 0.05
    index = torch.randint_like(x, len(special), dtype=torch.long)
    return torch.where(pick, special[index], x)


def make_primals(
    *, num_tokens: int, dim: int, num_queries: int, query: int, slot: int
) -> list[torch.Tensor]:
    """``x_TD`` (query ``query`` of an fp32 ``[T, Q, D]`` block mix),
    ``message_TD`` (slot ``slot`` of the fp32 ``[T, 4, D]`` message mix) and
    the contiguous fp32 ``forget_TD`` and ``gain_TD``, all with
    ``with_special_values``; each takes a gradient."""
    kw = dict(device="cuda", dtype=torch.float32)
    x_TQD = with_special_values(torch.randn(num_tokens, num_queries, dim, **kw))
    message_T4D = with_special_values(torch.randn(num_tokens, 4, dim, **kw))
    forget_TD, gain_TD = (
        with_special_values(2 * torch.randn(num_tokens, dim, **kw)) for _ in range(2)
    )
    return [
        x_TQD[:, query].requires_grad_(True),
        message_T4D[:, slot].requires_grad_(True),
        forget_TD.requires_grad_(True),
        gain_TD.requires_grad_(True),
    ]
