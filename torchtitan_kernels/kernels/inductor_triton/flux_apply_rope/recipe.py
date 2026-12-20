# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.flux_apply_rope import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_flux_apply_rope,
)


def _reference(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``native_flux_apply_rope`` for queries and keys of one shape, as every
    call site passes them. Dynamo resolves the branch with a guard that gives
    both one head-count symbol, so one kernel rotates both, reading
    ``freqs_cis`` once."""
    if xk.shape != xq.shape:
        raise ValueError(f"xq {tuple(xq.shape)} and xk {tuple(xk.shape)} differ")
    return native_flux_apply_rope(xq, xk, freqs_cis)


REFERENCE = _reference
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (each
# fp32 product rounded, then the sum; the frozen kernels compile without fp
# fusion, so no fma). Tiled 2D, rows (b, l, h) by the head dim, a row's
# freqs_cis offset divides the row index by H once per row, not per element.
# The backward's bf16 casts of freqs_cis take its gradient past
# realize_opcount_threshold's default (30 ops), where Inductor would write it
# in fp32 and cast it to bf16 in a second kernel. avoid_32bit_indexing_guards
# indexes with int64 wherever a size can't be proven to fit in int32, so each
# specialization runs every size (AGENTS.md, index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "realize_opcount_threshold": 1000,
    "avoid_32bit_indexing_guards": True,
}

# The head dim (128 in every Flux flavor) and each pair's 2x2 matrix compile
# as constants: xq's and xk's K, freqs_cis's K / 2, 2 and 2. B, L and H stay
# symbolic.
STATIC_DIMS = [(0, 3), (1, 3), (2, 3), (2, 4), (2, 5)]

_HEAD_DIM = 128


def _case(
    num_images: int,
    seq_len: int,
    num_heads: int,
    freqs_dtype: torch.dtype,
) -> dict[str, object]:
    return dict(
        num_images=num_images,
        seq_len=seq_len,
        num_heads=num_heads,
        head_dim=_HEAD_DIM,
        freqs_dtype=freqs_dtype,
    )


# One specialization per freqs_cis dtype: bf16 as FSDP casts the block inputs
# (every Flux recipe), fp32 as EmbedND builds it. Their sizes are the hints
# Inductor picks launch configs for.
SPECIALIZATIONS = {
    "bf16": _case(32, 768, 24, torch.bfloat16),
    "bf16_fp32_freqs": _case(32, 768, 24, torch.float32),
}

# Shapes the launch configs are tuned at: every recipe's dims at 4k to 256k
# tokens (B = tokens // L images).
TUNE_CASES = [
    _case(max(2, t // d["L"]), d["L"], d["H"], dtype)
    for d in sorted(
        {tuple(sorted(d.items())): d for d in MODEL_DIMS.values()}.values(),
        key=str,
    )
    for t in (2**i for i in range(12, 19))
    for dtype in (torch.bfloat16, torch.float32)
]

# Image counts, sequence lengths and head counts other than the
# specializations' hints.
VERIFY_CASES = [
    _case(b, seq_len, h, dtype)
    for b, seq_len, h in [
        (2, 2, 2),
        (3, 129, 12),
        (4, 256, 12),
        (5, 7, 3),
        (64, 512, 24),
        (7, 1000, 24),
    ]
    for dtype in (torch.bfloat16, torch.float32)
]


def flux_freqs_cis(
    num_images: int, seq_len: int, head_dim: int, dtype: torch.dtype
) -> torch.Tensor:
    """``EmbedND``'s ``[B, L, 1, K / 2, 2, 2]`` rotations of Flux's position
    ids: text tokens at (0, 0, 0) (identity matrices, with a -0.0), then image
    patches at (0, row, column) of a 16-wide grid. Flux's axes split K = 128
    as (16, 56, 56); other K split in the same proportions."""
    num_text = seq_len // 2
    index_I = torch.arange(seq_len - num_text, device="cuda")
    image_I3 = torch.stack(
        [torch.zeros_like(index_I), index_I // 16, index_I % 16], dim=-1
    )
    ids_L3 = torch.cat([image_I3.new_zeros(num_text, 3), image_I3]).float()
    ids_BL3 = ids_L3.expand(num_images, seq_len, 3)
    axes_dim = (head_dim // 8, 7 * head_dim // 16, 7 * head_dim // 16)
    rotations = []
    for axis, dim in enumerate(axes_dim):
        # torchtitan's rope(): cos, -sin, sin, cos of position * omega.
        scale = torch.arange(0, dim, 2, dtype=torch.float32, device="cuda") / dim
        angles_BLF = ids_BL3[..., axis, None] * (1.0 / (10_000**scale))
        cos, sin = torch.cos(angles_BLF), torch.sin(angles_BLF)
        rotations.append(torch.stack([cos, -sin, sin, cos], -1).unflatten(-1, (2, 2)))
    return torch.cat(rotations, dim=-3).unsqueeze(2).to(dtype)


def make_primals(
    *,
    num_images: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    freqs_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """``xq`` and ``xk`` (contiguous bf16 ``[B, L, H, K]``, as Flux's QKNorm
    and the double blocks' text-image concat write them; they take a
    gradient) and ``freqs_cis`` (``flux_freqs_cis``; no gradient)."""
    shape = (num_images, seq_len, num_heads, head_dim)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    xq, xk = (torch.randn(shape, **kw).requires_grad_(True) for _ in range(2))
    return [xq, xk, flux_freqs_cis(num_images, seq_len, head_dim, freqs_dtype)]
