# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.8 Flash Next partial RoPE: rotate the first R channels of each head in the activation dtype.

Copies torchtitan's ``partial_rope`` local_compile region
(``torchtitan.models.qwen3_5.model.Qwen35Attention._partial_rope``) as Qwen3.8
Flash Next's ``QSAAttention`` (a ``Qwen35Attention``) runs it, with its
``MRoPE`` (``torchtitan.models.qwen3_8_flash_next.attention.MRoPE``): split
each head into its first R (rotary) and remaining D - R channels, rotate the
rotary channels as the ``rope`` region does (``_rotate_rope``; cos and sin cast to the
activation dtype), and concatenate them back::

    rotated_TNR, rotated_TKR = _rotate_rope(query_TND[..., :R], key_TKD[..., :R], ...)
    query_out_TND = cat([rotated_TNR, query_TND[..., R:]], -1)

R is the cache's rotary width (``cache_PC.shape[-1] // 2``, the ``MRoPE``
dim, which every flavor sets to the attention's ``rotary_dim``). Unlike
Qwen3.5's ``partial_rope``, the rotation runs in the activation dtype, so the
two differ in rounding. Qwen4 shares the Flash Next architecture.

Dims: T tokens (dynamic), N query heads, K key heads, D head dim, R rotary
channels, U = D - R unrotated channels, C = 2 * R cache row (cos then sin),
P cache positions (the run's max context length). ``MODEL_DIMS`` lists the
fixed dims of each model that runs the op; every flavor's ``mrope_section``
is ``[11, 11, 10]``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/qwen3_8_flash_next_partial_rope``).
      Needs ``positions`` (``[T]`` or ``[T, 3]``), which torchtitan's models
      pass.
"""

import enum
from collections.abc import Sequence

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.qwen3_8_flash_next_partial_rope import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B": {"N": 24, "K": 2, "D": 256, "R": 64},
    "Qwen4 35B-A3B": {"N": 16, "K": 2, "D": 256, "R": 64},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def _mrope_cache_rows(
    cache_PC: torch.Tensor, positions_T3: torch.Tensor, mrope_section: Sequence[int]
) -> torch.Tensor:
    """``MRoPE._compute_mrope_cache``: interleaved cos/sin rows for ``[T, 3]`` positions."""
    rotary_dim = cache_PC.shape[-1] // 2
    cos_cache_PR = cache_PC[:, :rotary_dim]
    sin_cache_PR = cache_PC[:, rotary_dim:]
    temporal_T = positions_T3[..., 0].long()
    cos_TR = cos_cache_PR[temporal_T]
    sin_TR = sin_cache_PR[temporal_T]
    half = rotary_dim // 2
    for section, offset in enumerate((1, 2), start=1):
        length = mrope_section[section] * 3
        low = torch.arange(offset, length, 3, device=cache_PC.device)
        columns = torch.cat([low, low + half])
        section_T = positions_T3[..., section].long()
        cos_TR[..., columns] = cos_cache_PR[:, columns][section_T]
        sin_TR[..., columns] = sin_cache_PR[:, columns][section_T]
    return torch.cat([cos_TR, sin_TR], dim=-1).unsqueeze(1)


def _cache_rows(
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    num_tokens: int,
    mrope_section: Sequence[int],
) -> torch.Tensor:
    """``MRoPE._reshape_cache``: each token's cos/sin row, ``[T, 1, C]``."""
    if positions is not None and positions.ndim == 2:
        if positions.shape[-1] != 3:
            raise ValueError(
                "2D MRoPE positions must have shape (num_tokens, 3), "
                f"got {tuple(positions.shape)}."
            )
        return _mrope_cache_rows(cache_PC, positions, mrope_section)
    if positions is None:
        cache_TC = cache_PC[:num_tokens]
    else:
        cache_TC = cache_PC[positions]
    return cache_TC.view(num_tokens, 1, cache_PC.shape[-1])


def _rotate_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    inverse: bool = False,
    mrope_section: Sequence[int],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """The rotation of torchtitan's ``rope`` region (``MRoPE``), the same ops."""
    cache_T1C = _cache_rows(positions, cache_PC, query_TNR.shape[0], mrope_section)
    if inverse:
        raise NotImplementedError("MRoPE does not support inverse rotation")
    rotary_dim = query_TNR.shape[-1]
    cos_T1R = cache_T1C[..., :rotary_dim].to(query_TNR.dtype)
    sin_T1R = cache_T1C[..., rotary_dim:].to(query_TNR.dtype)

    def rotate(x_TNR: torch.Tensor) -> torch.Tensor:
        first_TNR, second_TNR = x_TNR.chunk(2, -1)
        return x_TNR * cos_T1R + torch.cat((-second_TNR, first_TNR), -1) * sin_T1R

    query_out_TNR = rotate(query_TNR)
    return query_out_TNR if key_TKR is None else (query_out_TNR, rotate(key_TKR))


def native_qwen3_8_flash_next_partial_rope(
    query_TND: torch.Tensor,
    key_TKD: torch.Tensor,
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    mrope_section: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    rotary_dim = cache_PC.shape[-1] // 2
    query_TNR, query_TNU = query_TND[..., :rotary_dim], query_TND[..., rotary_dim:]
    key_TKR, key_TKU = key_TKD[..., :rotary_dim], key_TKD[..., rotary_dim:]
    query_TNR, key_TKR = _rotate_rope(
        query_TNR, key_TKR, positions, cache_PC, mrope_section=mrope_section
    )
    query_TND = torch.cat([query_TNR, query_TNU], dim=-1)
    key_TKD = torch.cat([key_TKR, key_TKU], dim=-1)
    return query_TND, key_TKD


def qwen3_8_flash_next_partial_rope(
    query_TND: torch.Tensor,
    key_TKD: torch.Tensor,
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    mrope_section: Sequence[int],
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the first R channels of each query and key head with Flash Next's MRoPE.

    Args:
        query_TND: The query, ``[T, N, D]``.
        key_TKD: The key, ``[T, K, D]``.
        positions: Each token's position, ``[T]`` int64, its (temporal,
            height, width) positions, ``[T, 3]`` int64, or ``None`` for
            ``0..T-1``.
        cache_PC: The fp32 ``MRoPE`` cache, ``[P, 2 * R]``: each position's
            cos, then sin, of its angles (each frequency twice).
        mrope_section: How many of the R / 2 frequencies follow each of the
            temporal, height and width positions (``MRoPE.Config``'s).
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        The query ``[T, N, D]`` and key ``[T, K, D]`` with their first R
        channels per head rotated, each in its input's dtype, forward and
        backward (the cache and positions take no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), inputs it doesn't support
            (``inductor_triton``: no ``positions``), or 2D positions that are
            not ``[T, 3]``.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_qwen3_8_flash_next_partial_rope(
            query_TND, key_TKD, positions, cache_PC, mrope_section=mrope_section
        )
    _NUMERICS[backend].check()
    if positions is None:
        raise ValueError(
            f"The {backend} backend needs positions; torchtitan's models pass them."
        )
    query_out_TND, key_out_TKD = _INDUCTOR_TRITON_REGION(
        query_TND, key_TKD, positions, cache_PC, mrope_section=mrope_section
    )
    return query_out_TND, key_out_TKD
