# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.qwen3_8_flash_next_rope import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_qwen3_8_flash_next_rope,
)

REFERENCE = native_qwen3_8_flash_next_rope
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops). Inductor keeps its bounds checks on the positions
# (assert_indirect_indexing), as eager indexing does. No 2D tiling: with R
# static, 1D kernels index each element with constant divisions, as
# torch.compile's do; the indexer key's 2D-tiled backward took up to 1.4x
# torch.compile's time.
INDUCTOR_CONFIG = {"avoid_32bit_indexing_guards": True, "strict_pointwise": True}

# Every flavor's MRoPE section (MRoPE.Config.mrope_section).
MROPE_SECTION = (11, 11, 10)
# torchtitan's cache length: the run's max context length.
_CONTEXT_LENGTH = 4096
POSITIONS = ("text", "multimodal")
# Every flavor's rotary width R.
ROTARY_DIM = 64


def _head_dim(call_site: str) -> int:
    """The attention rotates the first R of 256 channels per head, the indexer
    the first R of 128."""
    return 256 if call_site.endswith("attention") else 128


def _case(
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    positions: str,
    rotary_dim: int = ROTARY_DIM,
    context_length: int = _CONTEXT_LENGTH,
) -> dict:
    """``num_kv_heads=0``: no key (``key_TKR=None``), as the indexer calls it."""
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        positions=positions,
        rotary_dim=rotary_dim,
        context_length=context_length,
        scalars={"mrope_section": MROPE_SECTION},
    )


# Every dim is symbolic (Inductor compiles a symbolic size as >= 2), except
# the rotary width R, 64 in every flavor, and the 3 of multimodal [T, 3]
# positions. With R symbolic, the kernels split each head at R // 2 with
# masks and offsets they can't prove aligned, so they load the halves
# unvectorized (up to 1.5x torch.compile's time). So one specialization per
# call site and positions kind covers every token count, head count, head
# stride and cache length: the attention's (query and key), the indexer
# query's (no key), and the indexer key's (no key, one head: a size-1 dim is
# a constant). Every specialization indexes with int64
# (avoid_32bit_indexing_guards), so each runs every size. Their sizes are the
# hints Inductor picks launch configs for, and the hints AOTAutograd's
# partitioner weighs what to save for the backward with, as torch.compile's
# static sizes do: below about 8k tokens the gathered cos and sin ([T, R]
# each) cost less than the cache, so the forward writes them and the backward
# reads them; above, the forward saves only the inputs and the backward
# gathers again. Neither choice is within 1.25x of torch.compile at both 4k
# and 256k tokens, so text positions (the models' training data) get both:
# compiled at 64k tokens for 32k tokens or more (SPECIALIZATION_MIN_SIZES,
# listed first), and at 4k tokens (_few_tokens) below.
# The indexer query (4 heads) is small enough that below 8k tokens a forward
# that saves only the inputs wins too: one kernel instead of two, and a
# backward as fast (4k tokens: forward 11.0 -> 8.7 us, backward 8.9 -> 8.7
# us); at 8k its backward would take 2 us more. So its _few_tokens starts at
# 8k tokens, compiled there with a cache longer than the gathered rows so the
# partitioner still saves them, and _fewest_tokens, compiled at 4k tokens with
# a cache shorter than them, takes the rest.
_LAYOUTS = {
    "attention": (16, 2, 256),
    "indexer_query": (4, 0, 128),
    "indexer_key": (1, 0, 128),
}
_MANY_TOKENS = 2**15
_INDEXER_QUERY_FEW_TOKENS = 2**13


def _specializations() -> dict[str, dict]:
    """In dispatch order: a min-size copy before the one it takes inputs from."""
    specs = {}
    for layout, (n, k, w) in _LAYOUTS.items():
        for positions in POSITIONS:
            name = f"bf16_{layout}_{positions}"
            specs[name] = _case(2**16, n, k, w, positions)
            if positions == "text" and layout == "indexer_query":
                t = _INDEXER_QUERY_FEW_TOKENS
                specs[f"{name}_few_tokens"] = _case(
                    t, n, k, w, positions, context_length=t
                )
                specs[f"{name}_fewest_tokens"] = _case(
                    4096, n, k, w, positions, context_length=1024
                )
            elif positions == "text":
                specs[f"{name}_few_tokens"] = _case(4096, n, k, w, positions)
    return specs


SPECIALIZATIONS = _specializations()
SPECIALIZATION_MIN_SIZES = {
    **{f"bf16_{layout}_text": {(0, 0): _MANY_TOKENS} for layout in _LAYOUTS},
    "bf16_indexer_query_text_few_tokens": {(0, 0): _INDEXER_QUERY_FEW_TOKENS},
}


def _static_dims(name: str) -> list[tuple[int, int]]:
    """R of the query and key, and the 3 of multimodal positions, indexing
    the tensor arguments: the query, the key if any, positions, the cache."""
    key = 1 if "attention" in name else 0
    dims = [(0, 2)] + ([(1, 2)] if key else [])
    return dims + ([(1 + key, 1)] if "multimodal" in name else [])


SPECIALIZATION_STATIC_DIMS = {name: _static_dims(name) for name in SPECIALIZATIONS}

# Every call site's heads, with text positions (the models' training data),
# at 4k to 256k tokens, up to 2^31 elements per tensor: tuning holds copies
# of every launch's arguments and outputs.
TUNE_CASES = [
    _case(t, d["N"], d.get("K", 0), _head_dim(site), "text")
    for site, d in sorted(MODEL_DIMS.items())
    for t in (2**i for i in range(12, 19))
    if t * d["N"] * _head_dim(site) <= 2**31
]

# Token counts, head counts, head strides and cache lengths other than the
# specializations' hints.
VERIFY_CASES = [
    _case(t, n, k, w, positions, context_length=p)
    for positions in POSITIONS
    for t, n, k, w, p in [
        (2, 2, 2, 128, 64),
        (7, 6, 3, 256, 100),
        (1000, 24, 2, 256, 4096),
        (129, 4, 0, 192, 300),
        (5, 3, 0, 128, 64),
        (129, 1, 0, 128, 4096),
        (3, 1, 0, 256, 10),
    ]
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    positions: str,
    rotary_dim: int,
    context_length: int,
) -> list[torch.Tensor | None]:
    """``query_TNR``, ``key_TKR`` (None if ``num_kv_heads`` is 0), positions
    and ``cache_PC``.

    The query and key are the first ``rotary_dim`` channels of ``head_dim``
    wide normed heads, as the attention and indexer pass them. Positions are
    ``[T]`` (``"text"``) or ``[T, 3]`` (``"multimodal"``), random: the
    kernel gathers cache rows in any order. Only the query and key take a
    gradient: positions are int64, and the cache is a buffer.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    query_TNW = torch.randn(num_tokens, num_heads, head_dim, **kw)
    key_TKR = None
    if num_kv_heads:
        key_TKW = torch.randn(num_tokens, num_kv_heads, head_dim, **kw)
        key_TKR = key_TKW[..., :rotary_dim].detach().requires_grad_(True)
    shape = (num_tokens,) if positions == "text" else (num_tokens, 3)
    positions_T = torch.randint(0, context_length, shape, device="cuda")
    cache_PC = torch.randn(context_length, 2 * rotary_dim, device="cuda")
    # detach: the views become leaves.
    return [
        query_TNW[..., :rotary_dim].detach().requires_grad_(True),
        key_TKR,
        positions_T,
        cache_PC,
    ]
