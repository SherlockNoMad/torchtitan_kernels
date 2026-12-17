# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.mla_kv import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_mla_kv_by_nope_dim,
)

REFERENCE = native_mla_kv_by_nope_dim
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# k_shared_TR's layouts: mla_qk's rotated key (contiguous, DeepSeek-V3 and
# Kimi K2.7), or the last R columns of wkv_a's [T, 512 + R] output (Kimi K3).
LAYOUTS = ("contiguous", "kv_lora_slice")
_KV_LORA_RANK = 512
# N, R, V: the same in every model.
_N, _R, _V = 128, 64, 128


def _case(num_tokens: int, num_heads: int, layout: str) -> dict:
    return dict(num_tokens=num_tokens, num_heads=num_heads, layout=layout)


# nope_head_dim compiles as a constant (128 in every model). One
# specialization per layout, T and H symbolic, plus an int64-indexed copy
# compiled where k_THK, the smallest tensor that reaches 2^31 elements by 1M
# tokens (at 16 heads), does: 700k tokens at 16 heads.
SPECIALIZATIONS = {
    f"bf16_{layout}{suffix}": _case(num_tokens, 16, layout)
    for layout in LAYOUTS
    for suffix, num_tokens in (
        ("", 4096),
        ("_int64_indexing", -(-(2**31) // (16 * (_N + _R)))),
    )
}

# Every model's heads in its layout at 4k to 256k tokens, up to 2^31 elements
# per tensor (kv_THP, 256 channels per head, is the largest).
TUNE_CASES = [
    _case(2**i, h, layout)
    for h, layout in sorted(
        {
            (d["H"], "kv_lora_slice" if name.startswith("Kimi K3") else "contiguous")
            for name, d in MODEL_DIMS.items()
        }
    )
    for i in range(12, 19)
    if 2**i * h * (_N + _V) <= 2**31
]

VERIFY_CASES = [
    _case(t, h, layout)
    for t, h in ((2, 2), (129, 16), (1000, 96), (4096, 128))
    for layout in LAYOUTS
]


def make_primals(*, num_tokens: int, num_heads: int, layout: str) -> list:
    """``kv_THP`` (contiguous), ``k_shared_TR`` in ``layout``, and
    ``nope_head_dim``; both tensors take a gradient."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    kv_THP = torch.randn(num_tokens, num_heads, _N + _V, **kw)
    if layout == "kv_lora_slice":
        k_shared_TR = torch.randn(num_tokens, _KV_LORA_RANK + _R, **kw)[
            :, _KV_LORA_RANK:
        ]
    else:
        k_shared_TR = torch.randn(num_tokens, _R, **kw)
    return [kv_THP.requires_grad_(True), k_shared_TR.detach().requires_grad_(True), _N]
