# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.attention_residual import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_attention_residual,
)

REFERENCE = native_attention_residual
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor compute as CUDA eager does (accurate rsqrt,
# exp and division); its reductions still sum in their own order. Inductor
# fuses the backward's row reductions with the weight gradients' column partial
# sums (a mix-order reduction); in strict mode only from 4096 tokens, with that
# as a guard, so a specialization would reject shorter inputs. Non-strict mode
# fuses at any size, without guards.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "triton.mix_order_reduction_non_strict_mode": True,
}

# The residual RMSNorm's eps in Kimi K3 and K3.1.
EPS = 1e-5
_SCALARS = {"eps": EPS}


def _case(num_tokens: int, num_entries: int, has_partial: bool, dim: int = 7168):
    return dict(
        num_tokens=num_tokens,
        num_entries=num_entries,
        has_partial=has_partial,
        dim=dim,
        scalars=_SCALARS,
    )


# A partial block is a tensor or None, a constant, and Inductor compiles a
# block residual of one entry with N static (a size of 1), so there is one
# specialization per model pattern: a partial block after N >= 2 entries, after
# 1 entry, and no partial block after N >= 2 entries (a block's first layer,
# never with fewer than 2 values). Per pattern, the models' D (7168) compiles
# static in two specializations (each row's reductions over D stay in
# registers, and the index math is constant), and two with D symbolic,
# compiled at a D no model uses, run any other D; T and N are symbolic in all.
# The first of each pair runs up to 2^31 - 1 elements of the largest tensor;
# the second, int64-indexed, is compiled where the output (T x D), the
# smallest tensor that can reach 2^31 elements, does, with 2 entries to keep
# the inputs small. The scores and probabilities (T x N) stay far below 2^31,
# so their int32 guards always hold.
_PATTERNS = {
    "bf16_partial": (8, True),
    "bf16_partial_1_entry": (1, True),
    "bf16": (8, False),
}
_MODEL_DIM = 7168
_OTHER_DIM = 4096
SPECIALIZATIONS = {}
# D in each tensor argument (partial_block_TD, if any, block_residual_TND,
# projection_weight_1D, norm_weight_D), pinned in the D-specific ones.
SPECIALIZATION_STATIC_DIMS = {}
for _name, (_n, _partial) in _PATTERNS.items():
    for _dim, _suffix in [(_MODEL_DIM, f"_{_MODEL_DIM}"), (_OTHER_DIM, "")]:
        _int64_tokens = -(-(2**31) // _dim)
        for _spec, _case_kw in [
            (f"{_name}{_suffix}", _case(4096, _n, _partial, _dim)),
            (
                f"{_name}{_suffix}_int64_indexing",
                _case(_int64_tokens, min(_n, 2), _partial, _dim),
            ),
        ]:
            SPECIALIZATIONS[_spec] = _case_kw
            if _dim == _MODEL_DIM:
                SPECIALIZATION_STATIC_DIMS[_spec] = (
                    ((0, 1), (1, 2), (2, 1), (3, 0))
                    if _partial
                    else ((0, 2), (1, 1), (2, 0))
                )

# Every model's dim with the most entries (8) and with 1 (and a partial block),
# and with 8 and no partial block, at 4k to 256k tokens, up to 2^31 - 1
# elements of the entries.
TUNE_CASES = [
    _case(t, n, partial, d["D"])
    for d in {d["D"]: d for d in MODEL_DIMS.values()}.values()
    for n, partial in ((8, True), (1, True), (8, False))
    for t in (2**i for i in range(12, 19))
    if t * (n + partial) * d["D"] < 2**31
]

VERIFY_CASES = [
    _case(t, n, partial, dim)
    for t, n, partial, dim in [
        (2, 4, True, 7168),
        (129, 1, True, 7168),
        (129, 2, False, 7168),
        (4096, 8, True, 7168),
        (1000, 3, False, 7168),
        (7, 5, True, 40),
    ]
]


def make_primals(*, num_tokens: int, num_entries: int, has_partial: bool, dim: int):
    """``partial_block_TD`` (or None), ``block_residual_TND``,
    ``projection_weight_1D`` and ``norm_weight_D``, as the op's tests make
    them: entries of growing scale, a small projection, a norm weight near 1."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    scale_N1 = torch.linspace(1, 4, num_entries, **kw).unsqueeze(-1)
    block_residual_TND = torch.randn(num_tokens, num_entries, dim, **kw) * scale_N1
    block_residual_TND.requires_grad_(True)
    partial_block_TD = (
        torch.randn(num_tokens, dim, **kw).requires_grad_(True) if has_partial else None
    )
    projection_weight_1D = (0.02 * torch.randn(1, dim, **kw)).requires_grad_(True)
    norm_weight_D = (1 + 0.1 * torch.randn(dim, **kw)).requires_grad_(True)
    return [partial_block_TD, block_residual_TND, projection_weight_1D, norm_weight_D]
