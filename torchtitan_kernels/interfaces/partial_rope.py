# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Partial RoPE: rotate the first R channels of each query/key head with Qwen3.5's MRoPE.

Copies torchtitan's ``partial_rope`` local_compile region in Qwen3.5
(``torchtitan.models.qwen3_5.model.Qwen35Attention._partial_rope``) with its
``MRoPE`` (``torchtitan.models.qwen3_5.rope.MRoPE``, a ``CosSinRoPE``):
split each head into its first R (rotary) and remaining D - R channels,
rotate the rotary channels as ``CosSinRoPE`` does (rotate-half in fp32), and
concatenate them back::

    cos_T1R, sin_T1R = rows of cache_PC for each token (see below)
    x = query_TND[..., :R].float()
    rotated = (x * cos_T1R + cat(-x[..., R/2:], x[..., :R/2]) * sin_T1R).type_as(query_TND)
    query_out_TND = cat([rotated, query_TND[..., R:]], -1)

and the same for the key. Each token's cos/sin row is ``MRoPE``'s:

- ``[T]`` text positions (or ``None`` for ``0..T-1``): the cache row at the
  position, as ``CosSinRoPE``;
- ``[T, 3]`` multimodal (temporal, height, width) positions: the row at the
  temporal position, with the interleaved height and width columns
  (``mrope_section``) taken from the rows at those positions.

R is the cache's rotary width (``cache_PC.shape[-1] // 2``, the ``MRoPE``
dim, which every flavor sets to the attention's ``rotary_dim``). The cache
takes no gradient (it is a buffer). torchtitan's async bounds check on the
positions is left out; it does not change any output. Qwen3.8 Flash Next's
attention runs the same method with a different RoPE (see
``qwen3_8_flash_next_partial_rope``).

Dims: T tokens (dynamic), N query heads, K key heads, D head dim, R rotary
channels, U = D - R unrotated channels, C = 2 * R cache row (cos then sin),
P cache positions (the run's max context length). ``MODEL_DIMS`` lists the
fixed dims of each model that runs the op; every flavor's ``mrope_section``
is ``[11, 11, 10]``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/partial_rope``). Needs
      ``positions`` (``[T]`` or ``[T, 3]``), which torchtitan's models pass.
    - TRITON: a hand-written Triton kernel (``kernels/triton/partial_rope``),
      one launch forward and one backward for the query and key, rotating
      each head's first R channels and copying the rest. Bitwise with native.
      Needs ``positions`` too; takes any T, N and K and any strides; other
      inputs raise ``ValueError``.
"""

import enum
from collections.abc import Sequence

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.partial_rope import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.partial_rope import (
    partial_rope as _triton_partial_rope,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, including observed TP cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 0.8B": {"N": 8, "K": 2, "D": 256, "R": 64},
    "Qwen3.5 2B": {"N": 8, "K": 2, "D": 256, "R": 64},
    "Qwen3.5 4B": {"N": 16, "K": 4, "D": 256, "R": 64},
    "Qwen3.5 9B": {"N": 16, "K": 4, "D": 256, "R": 64},
    "Qwen3.5 27B": {"N": 24, "K": 4, "D": 256, "R": 64},
    "Qwen3.5 35B-A3B": {"N": 16, "K": 2, "D": 256, "R": 64},
    "Qwen3.5 122B-A10B": {"N": 32, "K": 2, "D": 256, "R": 64},
    "Qwen3.5 397B-A17B": {"N": 32, "K": 2, "D": 256, "R": 64},
    "Qwen3.6 27B": {"N": 24, "K": 4, "D": 256, "R": 64},
    "Qwen3.6 27B (TP4)": {"N": 6, "K": 1, "D": 256, "R": 64},
    "Qwen3.6 35B-A3B": {"N": 16, "K": 2, "D": 256, "R": 64},
    "Qwen3.6 35B-A3B (TP2)": {"N": 8, "K": 1, "D": 256, "R": 64},
    "Qwen3.8 27B": {"N": 24, "K": 4, "D": 256, "R": 64},
    "Qwen3.8 27B (TP4)": {"N": 6, "K": 1, "D": 256, "R": 64},
    "Qwen3.8 2.4T-A95B": {"N": 64, "K": 4, "D": 256, "R": 64},
    "Qwen3.8 2.4T-A95B (TP4)": {"N": 16, "K": 1, "D": 256, "R": 64},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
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


def _rotate_half(x_TNR: torch.Tensor) -> torch.Tensor:
    x1_TNR = x_TNR[..., : x_TNR.shape[-1] // 2]
    x2_TNR = x_TNR[..., x_TNR.shape[-1] // 2 :]
    return torch.cat((-x2_TNR, x1_TNR), dim=-1)


def native_partial_rope(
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

    cache_T1C = _cache_rows(positions, cache_PC, query_TNR.shape[0], mrope_section)
    cos_T1R = cache_T1C[..., :rotary_dim]
    sin_T1R = cache_T1C[..., rotary_dim:]
    query_f_TNR = query_TNR.float()
    query_out_TNR = (query_f_TNR * cos_T1R) + (_rotate_half(query_f_TNR) * sin_T1R)
    key_f_TKR = key_TKR.float()
    key_out_TKR = (key_f_TKR * cos_T1R) + (_rotate_half(key_f_TKR) * sin_T1R)
    query_TNR, key_TKR = query_out_TNR.type_as(query_TNR), key_out_TKR.type_as(key_TKR)

    query_TND = torch.cat([query_TNR, query_TNU], dim=-1)
    key_TKD = torch.cat([key_TKR, key_TKU], dim=-1)
    return query_TND, key_TKD


def partial_rope(
    query_TND: torch.Tensor,
    key_TKD: torch.Tensor,
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    mrope_section: Sequence[int],
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the first R channels of each query and key head with Qwen3.5's MRoPE.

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
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        The query ``[T, N, D]`` and key ``[T, K, D]`` with their first R
        channels per head rotated, each in its input's dtype, forward and
        backward (the cache and positions take no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), inputs it doesn't support
            (``inductor_triton``: no ``positions``; ``triton``: no
            ``positions``, see its ``kernels.covers``), or 2D positions that
            are not ``[T, 3]``.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_partial_rope(
            query_TND, key_TKD, positions, cache_PC, mrope_section=mrope_section
        )
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        return _triton_partial_rope(
            query_TND, key_TKD, positions, cache_PC, mrope_section=mrope_section
        )
    if positions is None:
        raise ValueError(
            f"The {backend} backend needs positions; torchtitan's models pass them."
        )
    query_out_TND, key_out_TKD = _INDUCTOR_TRITON_REGION(
        query_TND, key_TKD, positions, cache_PC, mrope_section=mrope_section
    )
    return query_out_TND, key_out_TKD
