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
rotary channels with ``qwen3_8_flash_next_rope`` (cos and sin cast to the
activation dtype), and concatenate them back::

    rotated_TNR, rotated_TKR = qwen3_8_flash_next_rope(query_TND[..., :R], key_TKD[..., :R], ...)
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
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.interfaces.qwen3_8_flash_next_rope import (
    native_qwen3_8_flash_next_rope,
)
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


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record,
# verification/records/qwen3_8_flash_next_partial_rope.json.
_SAFETY: dict[str, Safety] = {
    Backend.INDUCTOR_TRITON.value: Safety(
        memory_safe=True,
        race_free=True,
        terminates=True,
        initialized=True,
        schedule_deterministic=True,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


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
    query_TNR, key_TKR = native_qwen3_8_flash_next_rope(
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
