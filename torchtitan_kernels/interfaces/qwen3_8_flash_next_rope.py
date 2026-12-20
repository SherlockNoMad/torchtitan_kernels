# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.8 Flash Next RoPE: MRoPE rotate-half in the activation dtype.

Copies torchtitan's ``rope`` local_compile region
(``torchtitan.models.common.rope.CosSinRoPE.forward``) for Qwen3.8 Flash
Next's ``MRoPE`` (``torchtitan.models.qwen3_8_flash_next.attention.MRoPE``):
Qwen3.5's ``MRoPE`` cache rows, with cos and sin cast to the activation dtype
before the rotation (no fp32 upcast)::

    cos_T1R, sin_T1R = rows of cache_PC for each token, cast to query_TNR.dtype
    first, second = query_TNR.chunk(2, -1)
    out_TNR = query_TNR * cos_T1R + cat(-second, first) * sin_T1R

Each token's cos/sin row is Qwen3.5 ``MRoPE``'s:

- ``[T]`` text positions (or ``None`` for ``0..T-1``): the cache row at the
  position;
- ``[T, 3]`` multimodal (temporal, height, width) positions: the row at the
  temporal position, with the interleaved height and width columns
  (``mrope_section``) taken from the rows at those positions.

``key_TKR`` may be ``None``: only the query is rotated and returned. The cache
takes no gradient (it is a buffer). torchtitan's async bounds check on the
positions is left out; it does not change any output. The attention runs it
inside ``partial_rope`` (see ``qwen3_8_flash_next_partial_rope``); the QSA
indexer calls it directly on its query and pooled block keys. Qwen4 shares the
Flash Next architecture.

Dims: T tokens (dynamic; pooled blocks for the indexer key), N query heads,
K key heads (absent where the caller rotates only the query), R rotary width,
C = 2 * R cache row (cos then sin), P cache positions (the run's max context
length). ``MODEL_DIMS`` lists the fixed dims of each model that runs the op,
by call site; every flavor's ``mrope_section`` is ``[11, 11, 10]``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/qwen3_8_flash_next_rope``).
      Needs ``positions`` (``[T]`` or ``[T, 3]``), which torchtitan's models
      pass.
"""

import enum
from collections.abc import Sequence

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.qwen3_8_flash_next_rope import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor and call site, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    # Inside partial_rope: the first R of 256 channels per head.
    "Qwen3.8 Flash Next 125B-A6B attention": {"N": 24, "K": 2, "R": 64},
    # The first R of 128 channels per indexer head.
    "Qwen3.8 Flash Next 125B-A6B indexer query": {"N": 4, "R": 64},
    "Qwen3.8 Flash Next 125B-A6B indexer key": {"N": 1, "R": 64},
    "Qwen4 35B-A3B attention": {"N": 16, "K": 2, "R": 64},
    "Qwen4 35B-A3B indexer query": {"N": 4, "R": 64},
    "Qwen4 35B-A3B indexer key": {"N": 1, "R": 64},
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


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/qwen3_8_flash_next_rope.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First:
    # triton_poi_fused__to_copy_add_cat_index_mul_neg_slice_split_view_0 (forward): not
    # checked: first runs at 32769 tokens with 2097216 threads, over the 1048576 ptxv
    # can simulate here
    Backend.INDUCTOR_TRITON.value: Safety(
        memory_safe=False,
        race_free=False,
        terminates=False,
        initialized=False,
        schedule_deterministic=False,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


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


def native_qwen3_8_flash_next_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    inverse: bool = False,
    mrope_section: Sequence[int],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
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


def qwen3_8_flash_next_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    inverse: bool = False,
    mrope_section: Sequence[int],
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rotate the query (and key) with Flash Next's activation-dtype MRoPE.

    Args:
        query_TNR: The query, ``[T, N, R]``.
        key_TKR: The key, ``[T, K, R]``, or ``None`` to rotate only the query.
        positions: Each token's position, ``[T]`` int64, its (temporal,
            height, width) positions, ``[T, 3]`` int64, or ``None`` for
            ``0..T-1``.
        cache_PC: The fp32 ``MRoPE`` cache, ``[P, 2 * R]``: each position's
            cos, then sin, of its angles (each frequency twice).
        inverse: Must be False: like torchtitan's Flash Next ``MRoPE``, the op
            has no inverse rotation.
        mrope_section: How many of the R / 2 frequencies follow each of the
            temporal, height and width positions (``MRoPE.Config``'s).
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        The rotated query ``[T, N, R]`` if ``key_TKR`` is ``None``, else the
        rotated query and key, each in its input's dtype, forward and backward
        (the cache and positions take no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), inputs it doesn't support
            (``inductor_triton``: no ``positions``), or 2D positions that are
            not ``[T, 3]``.
        NotImplementedError: ``inverse``, as torchtitan raises.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend != Backend.NATIVE.value:
        _NUMERICS[backend].check()
        if inverse:
            raise NotImplementedError("MRoPE does not support inverse rotation")
        if positions is None:
            raise ValueError(
                f"The {backend} backend needs positions; torchtitan's models pass "
                "them."
            )
        outputs = _INDUCTOR_TRITON_REGION(
            query_TNR, key_TKR, positions, cache_PC, mrope_section=mrope_section
        )
        return outputs[0] if key_TKR is None else (outputs[0], outputs[1])
    return native_qwen3_8_flash_next_rope(
        query_TNR,
        key_TKR,
        positions,
        cache_PC,
        inverse=inverse,
        mrope_section=mrope_section,
    )
