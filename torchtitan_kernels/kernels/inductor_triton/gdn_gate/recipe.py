# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.gdn_gate import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_gdn_gate,
    PARAM_DTYPES,
)

REFERENCE = native_gdn_gate
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; the
# parameter gradients' sums over tokens still add in Inductor's order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# One specialization per parameter dtype, every dim symbolic: a and b are
# contiguous [T, H] (torchtitan's in_proj split copies them), and T * H stays
# far below 2^31 (128 heads at 1M tokens is 1.3e8). The parameter gradients'
# sums over tokens split into as many partial sums as suit the compile hint,
# and keep that count at every size, so each dtype has a copy compiled at
# 256k tokens for a_TH's 64k tokens and up (listed first: it takes those
# inputs). Sizes are the hints Inductor picks launch configs for.
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
LARGE_TOKENS = 2**16
SPECIALIZATIONS = {
    **{
        f"bf16_{name}_params_large_tokens": dict(
            num_tokens=2**18, num_heads=32, param_dtype=dtype
        )
        for name, dtype in _DTYPES.items()
    },
    **{
        f"bf16_{name}_params": dict(num_tokens=4096, num_heads=32, param_dtype=dtype)
        for name, dtype in _DTYPES.items()
    },
}
SPECIALIZATION_MIN_SIZES = {
    name: {(0, 0): LARGE_TOKENS} for name in SPECIALIZATIONS if "large" in name
}

# Every model's (H, parameter dtype) at 4k to 256k tokens.
TUNE_CASES = [
    dict(num_tokens=t, num_heads=h, param_dtype=dtype)
    for h, dtype in sorted(
        {(dims["H"], PARAM_DTYPES[model]) for model, dims in MODEL_DIMS.items()},
        key=str,
    )
    for t in (2**i for i in range(12, 19))
]

VERIFY_CASES = [
    dict(num_tokens=t, num_heads=h, param_dtype=dtype)
    for t, h in [(2, 16), (129, 12), (1000, 48), (4096, 128), (7, 3), (2**16, 12)]
    for dtype in (torch.float32, torch.bfloat16)
]


def make_primals(
    *, num_tokens: int, num_heads: int, param_dtype: torch.dtype
) -> list[torch.Tensor]:
    """``a_TH`` and ``b_TH``, bf16 ``[T, H]``, and ``A_log_H`` and
    ``dt_bias_H`` in ``param_dtype``, all requiring grad."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    a_TH = torch.randn(num_tokens, num_heads, **kw)
    b_TH = torch.randn(num_tokens, num_heads, **kw)
    # torchtitan's A_log init: log(uniform(0.01, 16)); dt_bias starts at 1.
    A_log_H = torch.empty(num_heads, device="cuda").uniform_(0.01, 16.0).log_()
    dt_bias_H = 1.0 + 0.5 * torch.randn(num_heads, device="cuda")
    return [
        a_TH.requires_grad_(True),
        b_TH.requires_grad_(True),
        A_log_H.to(param_dtype).requires_grad_(True),
        dt_bias_H.to(param_dtype).requires_grad_(True),
    ]
