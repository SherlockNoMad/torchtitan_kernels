# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.sparse_indexer_teacher import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_sparse_indexer_teacher,
)

REFERENCE = native_sparse_indexer_teacher
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor compute as CUDA eager does (accurate exp
# and division).
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Each flavor's (softmax_scale, num_heads): the main attention's 1 / sqrt(
# query-key head dim) (DeepSeek-V4's 512-wide heads; Kimi's 128 + 64 MLA
# dims), and its head count over all TP ranks.
_SCALARS = {
    "DeepSeek-V4 deepseek_v4_flash": (512**-0.5, 64),
    "DeepSeek-V4 deepseek_v4_pro": (512**-0.5, 128),
    "Kimi K3.1 Kimi-K3.1-Pro": (192**-0.5, 96),
}

# The loss runs one chunk of up to 128 queries at a time.
_CHUNK = 128


def _case(num_tokens: int, model: str, num_heads: int | None = None) -> dict:
    """``model``'s case; ``num_heads`` local heads (default: all, TP 1)."""
    scale, heads = _SCALARS[model]
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads or heads,
        num_slots=MODEL_DIMS[model]["K"],
        scalars=dict(softmax_scale=scale, num_heads=heads),
    )


# The scalars compile as constants: one specialization per flavor, with T, H
# (local heads under TP), K and the LSE's row stride symbolic. A chunk's
# tensors stay far below 2^31 elements.
SPECIALIZATIONS = {
    "fp32_scale512_heads64": _case(_CHUNK, "DeepSeek-V4 deepseek_v4_flash"),
    "fp32_scale512_heads128": _case(_CHUNK, "DeepSeek-V4 deepseek_v4_pro"),
    "fp32_scale192_heads96": _case(_CHUNK, "Kimi K3.1 Kimi-K3.1-Pro"),
}

# Every model's full chunk.
TUNE_CASES = [_case(_CHUNK, model) for model in MODEL_DIMS]

# Shorter last chunks, fewer slots (short documents) and TP-sharded heads.
VERIFY_CASES = [
    {**_case(t, model, h), "num_slots": k}
    for model, t, h, k in [
        ("DeepSeek-V4 deepseek_v4_flash", 2, 2, 2),
        ("DeepSeek-V4 deepseek_v4_flash", 37, 64, 512),
        ("DeepSeek-V4 deepseek_v4_pro", 128, 16, 1024),
        ("DeepSeek-V4 deepseek_v4_pro", 5, 128, 40),
        ("Kimi K3.1 Kimi-K3.1-Pro", 128, 96, 2048),
        ("Kimi K3.1 Kimi-K3.1-Pro", 77, 12, 300),
    ]
]


def make_primals(*, num_tokens: int, num_heads: int, num_slots: int) -> list:
    """``logits_THK`` fp32, ``attn_lse_TH`` fp32 (a transposed ``[H, N]``
    tensor sliced to the chunk: strides ``(1, N)``) and ``valid_TK`` bool;
    none takes a gradient."""
    scale = 512**-0.5
    logits_THK = torch.randn(num_tokens, num_heads, num_slots, device="cuda") / scale
    # The kernel's LSE covers the selected slots plus the window and the sink.
    lse_TH = torch.logsumexp(logits_THK * scale, dim=-1)
    lse_TH += torch.nn.functional.softplus(torch.randn_like(lse_TH))
    lse_HN = torch.cat((lse_TH.t(), torch.randn(num_heads, 3, device="cuda")), 1)
    attn_lse_TH = lse_HN.t()[:num_tokens]
    # Usable slots first: early tokens of a document have fewer candidates.
    num_valid_T = torch.randint(num_slots + 1, (num_tokens,), device="cuda")
    num_valid_T[0] = num_slots
    valid_TK = torch.arange(num_slots, device="cuda") < num_valid_T.unsqueeze(-1)
    return [logits_THK, attn_lse_TH, valid_TK]
