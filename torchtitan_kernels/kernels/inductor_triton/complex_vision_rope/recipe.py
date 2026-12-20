# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.complex_vision_rope import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_complex_vision_rope,
)


def _reference(
    query: torch.Tensor,
    key: torch.Tensor,
    rope_cache: torch.Tensor,
    *,
    inverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``native_complex_vision_rope`` for a query and key of one shape, as
    every call site passes them. Dynamo resolves the branch with a guard that
    gives both one head-count and head-dim symbol, so one kernel rotates both,
    reading ``rope_cache`` once."""
    if key.shape != query.shape:
        raise ValueError(
            f"query {tuple(query.shape)} and key {tuple(key.shape)} differ"
        )
    return native_complex_vision_rope(query, key, rope_cache, inverse=inverse)


REFERENCE = _reference
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (fp32
# math, bf16 rounding between ops). generate rewrites the complex multiply as
# eager's fp32 FMAs. Tiled 2D, rows (t, h) by the head dim, so a row's
# rope_cache offset divides the row index by H once per row. The backward's
# conjugate and casts take each gradient past realize_opcount_threshold's
# default (30 ops), where Inductor would write it in fp32 and cast it to bf16
# in a second kernel. avoid_32bit_indexing_guards indexes with int64 wherever
# a size can't be proven to fit in int32, so each specialization runs every
# size (AGENTS.md, index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "realize_opcount_threshold": 1000,
    "avoid_32bit_indexing_guards": True,
}


def _conj(c: torch.Tensor) -> object:
    """``aten._conj`` (the complex multiply's backward, ``grad *
    rope_cache.conj()``) as a select of the negated imaginary parts.
    generate's conj stacks the two parts, which the partitioner doesn't
    recompute: the forward would write the conjugate cache for the backward
    in a kernel of its own. Pointwise ops it recomputes in the backward from
    ``rope_cache``, so the forward is one kernel. The same bits."""
    if not c.is_complex():
        return NotImplemented
    c_real = torch.view_as_real(c)
    is_imag = torch.arange(2, device=c.device) == 1
    return torch.view_as_complex(torch.where(is_imag, -c_real, c_real))


DECOMPOSITIONS = {torch.ops.aten._conj.default: _conj}


def _case(num_tokens: int, num_heads: int, head_dim: int) -> dict[str, object]:
    return dict(
        num_tokens=num_tokens,
        num_heads=num_heads,
        head_dim=head_dim,
        scalars={"inverse": False},
    )


# Every caller passes a key and inverse=False. Every dim is symbolic
# (Inductor compiles a symbolic size as >= 2) and indexing is int64, so one
# specialization covers every patch count, head count and head dim, past 2^31
# elements included. Its sizes (Muse Glimmer 1.5's NaViT at 16k patches) are
# the hints Inductor picks launch configs for.
SPECIALIZATIONS = {"bf16": _case(16384, 16, 96)}

# Shapes the launch configs are tuned at: every model's dims at 4k to 256k
# patches.
TUNE_CASES = [
    _case(t, h, d)
    for h, d in sorted({(d["H"], d["D"]) for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
]

# Patch counts, head counts and head dims other than the specialization's
# hints.
VERIFY_CASES = [
    _case(t, h, d)
    for t, h, d in [
        (2, 2, 4),
        (7, 3, 32),
        (129, 16, 96),
        (1000, 16, 72),
        (129, 12, 128),
        (5, 4, 16),
        (4096, 8, 96),
        (33, 5, 40),
        (300, 2, 16),
    ]
]


def make_primals(
    *, num_tokens: int, num_heads: int, head_dim: int
) -> list[torch.Tensor]:
    """``query`` and ``key`` (contiguous bf16 ``[T, H, D]``, the q and k
    projections split into heads; they take a gradient) and ``rope_cache``
    (complex64 ``[T, 1, D / 2]``, unit rotations at random angles; no
    gradient)."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    shape = (num_tokens, num_heads, head_dim)
    query, key = (torch.randn(shape, **kw).requires_grad_(True) for _ in range(2))
    angles_T1F = 100 * torch.randn(num_tokens, 1, head_dim // 2, device="cuda")
    return [query, key, torch.polar(torch.ones_like(angles_T1F), angles_T1F)]
