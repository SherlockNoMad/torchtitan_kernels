# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Residual sum and offset RMSNorm: ``h = residual + delta``, ``(h, offset_rmsnorm(h))``.

Copies torchtitan's ``residual_sum_and_norm`` local_compile region
(``models.common.norm.residual_sum_and_norm``) with the ``OffsetRMSNorm``
module that Qwen3.5 passes as ``ffn_norm``: the attention output added to the
residual stream, and that sum normalized for the feed-forward by
``offset_rmsnorm`` (``(1 + weight) * h * rsqrt(mean(h^2, -1) + eps)`` in fp32,
cast back). The norm module becomes its weight and eps.

Dims: T tokens (dynamic), D model dim. ``MODEL_DIMS`` lists the fixed dims of
each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/residual_sum_and_offset_rmsnorm``) with each row's
      reductions, and the weight gradient's sum over rows, in ATen's order.
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take (fewer than 16 rows, other dtypes, layouts or
      D) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.interfaces.offset_rmsnorm import native_offset_rmsnorm
from torchtitan_kernels.kernels.triton.residual_sum_and_offset_rmsnorm import (
    covers as _triton_covers,
    residual_sum_and_offset_rmsnorm as _triton_residual_sum_and_offset_rmsnorm,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1). Qwen3.6 27B and 35B-A3B, and
# Qwen3.8 27B, reuse Qwen3.5's 27B and 35B-A3B configs.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 0.8B": {"D": 1024},
    "Qwen3.5 2B": {"D": 2048},
    "Qwen3.5 4B": {"D": 2560},
    "Qwen3.5 9B": {"D": 4096},
    "Qwen3.5 27B": {"D": 5120},
    "Qwen3.5 35B-A3B": {"D": 2048},
    "Qwen3.5 122B-A10B": {"D": 3072},
    "Qwen3.5 397B-A17B": {"D": 4096},
    "Qwen3.6 27B": {"D": 5120},
    "Qwen3.6 35B-A3B": {"D": 2048},
    "Qwen3.8 27B": {"D": 5120},
    "Qwen3.8 2.4T-A95B": {"D": 8192},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

# The norm is offset_rmsnorm's, which is not batch invariant in eager (see its
# numerics).
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above, so batch invariant only where native is
    # (ATen's row schedule changes below 16 rows).
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record,
# verification/records/residual_sum_and_offset_rmsnorm.json.
_SAFETY: dict[str, Safety] = {
    Backend.TRITON.value: Safety(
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


def native_residual_sum_and_offset_rmsnorm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    h_TD = residual_TD + delta_TD
    return h_TD, native_offset_rmsnorm(h_TD, weight_D, eps=eps)


def residual_sum_and_offset_rmsnorm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add ``delta_TD`` to the residual stream and offset-RMSNorm the sum.

    Args:
        residual_TD: The residual stream, ``[T, D]``.
        delta_TD: The block's output to add, ``[T, D]``.
        weight_D: The offset weight, ``[D]``.
        eps: Added to the mean square before the reciprocal square root.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(h_TD, (1 + weight_D) * h_TD * rsqrt(mean(h_TD^2, -1) + eps))`` with
        ``h_TD = residual_TD + delta_TD``, both ``[T, D]`` in the inputs'
        dtype, forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_residual_sum_and_offset_rmsnorm(
            residual_TD, delta_TD, weight_D, eps=eps
        )
    _NUMERICS[backend].check()
    if not _triton_covers(residual_TD, delta_TD, weight_D):
        # Inputs the kernels don't take (no model's at 16 tokens or more):
        # native, which is bitwise with itself.
        return native_residual_sum_and_offset_rmsnorm(
            residual_TD, delta_TD, weight_D, eps=eps
        )
    return _triton_residual_sum_and_offset_rmsnorm(
        residual_TD, delta_TD, weight_D, eps=eps
    )
