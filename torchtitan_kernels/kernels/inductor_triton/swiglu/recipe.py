# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.swiglu import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_swiglu,
)

# Called with gate_up_T2F alone: native never reads offsets.
REFERENCE = native_swiglu
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division), and DECOMPOSITIONS below
# computes the SiLU backward with ATen's fma. The cat limits at 0, as in
# torchtitan's region, make the backward write the gate and up gradients into
# their halves of [T, 2, F] from one kernel, instead of a kernel that computes
# both and picks one per element. avoid_32bit_indexing_guards indexes with
# int64 wherever a size can't be proven to fit in int32, so each
# specialization runs every token count (AGENTS.md, index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "max_pointwise_cat_inputs": 0,
    "max_complex_pointwise_cat_inputs": 0,
    "avoid_32bit_indexing_guards": True,
}


def _silu_backward_in_aten_order(grad: torch.Tensor, x: torch.Tensor):
    """``aten.silu_backward`` as ATen's CUDA kernel computes it, in fp32 and
    rounded once: ``grad * s * (1 + x * (1 - s))``, ``s = sigmoid(x)``, with
    nvcc contracting ``1 + x * (1 - s)`` into ``fma(x, 1 - s, 1)``. Inductor
    lowers ``addcmul(1, x, 1 - s)`` to that fma. Inductor's decomposition (and
    generate's, which follows eager for fp32 only) adds the product unfused,
    which differs from native for bf16 at 4 of the 2^32 (gradient, gate)
    pairs, all with a subnormal gradient."""
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return NotImplemented
    grad_f, x_f = grad.float(), x.float()
    s = torch.sigmoid(x_f)
    fma = torch.addcmul(torch.ones_like(x_f), x_f, 1 - s)
    return (grad_f * s * fma).to(grad.dtype)


DECOMPOSITIONS = {
    torch.ops.aten.silu_backward.default: _silu_backward_in_aten_order,
}

# One specialization per model hidden dim, with F static and T symbolic:
# Inductor tiles [T, F] in 1D, as torch.compile does, and finds each row's
# start by dividing by a constant. 2D tiling (triton.prefer_nd_tiling), which
# avoids the division when F is symbolic, ran the one all-symbolic
# specialization's forward at up to 1.14x torch.compile's time: rows read as
# separate short tiles, and at 256k tokens the Y grid's 65535-program cap
# forces 8-row tiles. "bf16" keeps F symbolic for hidden dims no model uses,
# compiled at one of them; its 1D tiles divide by F at run time, within 5% of
# the 2D tiles' time (1.04x forward at F = 6000 and 8000 and 64k tokens,
# faster at F = 1200 and in the backward).
_MODEL_HIDDEN_DIMS = sorted({d["F"] for d in MODEL_DIMS.values()})
SPECIALIZATIONS = {
    **{
        f"bf16_f{f}": dict(num_tokens=4096, hidden_dim=f, dtype=torch.bfloat16)
        for f in _MODEL_HIDDEN_DIMS
    },
    "bf16": dict(num_tokens=4096, hidden_dim=6000, dtype=torch.bfloat16),
}
SPECIALIZATION_STATIC_DIMS = {
    name: [(0, 2)] for name in SPECIALIZATIONS if name != "bf16"
}

# Shapes the launch configs are tuned at: every model's hidden dim, and
# "bf16"'s (which no model uses), at 4k to 256k tokens, from 2^23 elements of
# gate_up_T2F up to 2^31 (tuning holds copies of every launch's arguments and
# outputs). Smaller launches take under 10 us, where timings move in steps of
# about 2 us: at F = 256 and 4k tokens one config timed 6.6 us and the rest
# 8.7, which made the pick 9% slower than the best at 256k tokens.
# TODO: add 512k and 1M tokens.
TUNE_CASES = [
    dict(num_tokens=t, hidden_dim=f, dtype=torch.bfloat16)
    for f in [*_MODEL_HIDDEN_DIMS, SPECIALIZATIONS["bf16"]["hidden_dim"]]
    for t in (2**i for i in range(12, 19))
    if 2**23 <= t * 2 * f <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, hidden_dim=f, dtype=torch.bfloat16)
    for t, f in [
        (2, 2),
        (7, 3),
        (5, 40),
        (129, 768),
        (1000, 1408),
        (2048, 3584),
        (8192, 17408),
        (300, 53248),
    ]
]


def make_primals(
    *, num_tokens: int, hidden_dim: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``gate_up_T2F``, contiguous ``[T, 2, F]`` as ``w13`` returns it."""
    gate_up_T2F = torch.randn(num_tokens, 2, hidden_dim, device="cuda", dtype=dtype)
    return [gate_up_T2F.requires_grad_(True)]
