# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gated residual add residuals: ``residual_TSD + write_TS * update_TD``.

Copies torchtitan's ``gated_residual`` local_compile region in Qwen3.8 Flash
Next (``qwen3_8_flash_next.model.Qwen38FlashNextBlock.add_residuals``), which
Qwen4 reuses: a block's update (attention or MoE output) written to every
residual stream, scaled by that stream's write gate.

Dims: T tokens (dynamic), S residual streams, D model dim, C = S * D (the
streams side by side). ``MODEL_DIMS`` lists the fixed dims of each model that
runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gated_residual_add_residuals``).
      Bitwise with native: the write gradient's sum over D is ATen's, as
      native's is.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.gated_residual_add_residuals import (
    REGION as _INDUCTOR_TRITON_REGION,
)

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B-text": {"S": 4, "D": 2560},
    "Qwen4 35B-A3B": {"S": 4, "D": 2048},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # The output and the update and residual gradients are bitwise with
    # native. write_TS's gradient sums over D in Inductor's order, and the
    # int64-indexed specialization (2^31 elements and up) sums in another
    # order than the int32 one, so a sequence's write gradient can change with
    # the batch it runs in.
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_gated_residual_add_residuals(
    update_TD: torch.Tensor, residual_TC: torch.Tensor, write_TS: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    update_TSD = update_TD.unsqueeze(-2) * write_TS.unsqueeze(-1)
    return residual_TC + update_TSD.flatten(-2)


def gated_residual_add_residuals(
    update_TD: torch.Tensor,
    residual_TC: torch.Tensor,
    write_TS: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Write the update to every stream, scaled by its write gate.

    Args:
        update_TD: The block's update, ``[T, D]``.
        residual_TC: The residual streams, ``[T, C]``.
        write_TS: The per-stream write gates, ``[T, S]``.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``residual_TSD + write_TS * update_TD`` flattened to ``[T, C]``,
        forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gated_residual_add_residuals(update_TD, residual_TC, write_TS)
    _NUMERICS[backend].check()
    (out_TC,) = _INDUCTOR_TRITON_REGION(update_TD, residual_TC, write_TS)
    return out_TC
