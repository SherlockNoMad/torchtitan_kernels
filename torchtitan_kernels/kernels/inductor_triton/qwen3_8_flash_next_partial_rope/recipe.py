# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.qwen3_8_flash_next_partial_rope import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_qwen3_8_flash_next_partial_rope,
)

REFERENCE = native_qwen3_8_flash_next_partial_rope
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops). Inductor keeps its bounds checks on the positions
# (assert_indirect_indexing), as eager indexing does.
# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}

# Every flavor's MRoPE section (MRoPE.Config.mrope_section).
MROPE_SECTION = (11, 11, 10)
# torchtitan's cache length: the run's max context length.
_CONTEXT_LENGTH = 4096
POSITIONS = ("text", "multimodal")


def _case(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    positions: str,
    head_dim: int = 256,
    rotary_dim: int = 64,
    context_length: int = _CONTEXT_LENGTH,
) -> dict:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        positions=positions,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        context_length=context_length,
        scalars={"mrope_section": MROPE_SECTION},
    )


# Text positions (the models' training data) get a specialization per
# model's (N, K) with N, K, the head dim D and the cache's 2R constant:
# with them symbolic, the kernels split each head with masks and offsets
# they can't prove aligned, and the backward took up to 1.14x
# torch.compile's time (4k tokens). bf16_text, compiled at head counts no
# model runs, and bf16_multimodal keep every dim symbolic (except the 3 of
# multimodal [T, 3] positions), so together they cover every token count,
# head count, head dim, rotary width and cache length, past 2^31 elements
# included (int64 indexing). Their sizes are the hints Inductor picks launch
# configs for.
_STATIC_TEXT = {
    f"bf16_text_h{n}_kv{k}": _case(4096, n, k, "text", head_dim=w, rotary_dim=r)
    for n, k, w, r in sorted(
        {(d["N"], d["K"], d["D"], d["R"]) for d in MODEL_DIMS.values()}
    )
}
SPECIALIZATIONS = {
    **_STATIC_TEXT,
    "bf16_text": _case(4096, 12, 3, "text"),
    "bf16_multimodal": _case(4096, 16, 2, "multimodal"),
}
# query_TND's N and D, key_TKD's K and D, cache_PC's 2R; the 3 of multimodal
# positions.
SPECIALIZATION_STATIC_DIMS = {
    **{name: [(0, 1), (0, 2), (1, 1), (1, 2), (3, 1)] for name in _STATIC_TEXT},
    "bf16_multimodal": [(2, 1)],
}

# Every model's heads, with text positions (the models' training data), at
# 4k to 256k tokens, up to 2^31 elements per tensor: tuning holds copies of
# every launch's arguments and outputs.
TUNE_CASES = [
    _case(t, n, k, "text")
    for n, k in sorted({(d["N"], d["K"]) for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * n * 256 <= 2**31
]

# Token counts, head counts, head dims, rotary widths and cache lengths other
# than the specializations' hints.
VERIFY_CASES = [
    _case(t, n, k, positions, head_dim=d, rotary_dim=r, context_length=p)
    for positions in POSITIONS
    for t, n, k, d, r, p in [
        (2, 2, 2, 128, 64, 64),
        (7, 6, 2, 256, 64, 100),
        (1000, 24, 4, 256, 64, 4096),
        (129, 8, 2, 192, 64, 300),
        (129, 6, 3, 256, 64, 4096),
        (5, 3, 2, 256, 64, 64),
    ]
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    positions: str,
    head_dim: int,
    rotary_dim: int,
    context_length: int,
) -> list[torch.Tensor]:
    """``query_TND``, ``key_TKD``, positions and ``cache_PC``.

    The query and key are contiguous, as the q and k norms return them.
    Positions are ``[T]`` (``"text"``) or ``[T, 3]`` (``"multimodal"``),
    random: the kernel gathers cache rows in any order. Only the query and
    key take a gradient: positions are int64, and the cache is a buffer.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    query_TND = torch.randn(num_tokens, num_heads, head_dim, **kw)
    key_TKD = torch.randn(num_tokens, num_kv_heads, head_dim, **kw)
    shape = (num_tokens,) if positions == "text" else (num_tokens, 3)
    positions_T = torch.randint(0, context_length, shape, device="cuda")
    cache_PC = torch.randn(context_length, 2 * rotary_dim, device="cuda")
    return [
        query_TND.requires_grad_(True),
        key_TKD.requires_grad_(True),
        positions_T,
        cache_PC,
    ]
