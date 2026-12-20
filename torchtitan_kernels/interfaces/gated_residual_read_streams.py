# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gated residual read streams: ``mean_S(sigmoid(read_logits_TSD) * x_norm_TSD)``.

Copies torchtitan's ``gated_residual`` local_compile region in Qwen3.8 Flash
Next (``qwen3_8_flash_next.model.GatedResidual.read_streams``), which Qwen4
reuses: the block input, the average of the normalized residual streams, each
weighted elementwise by the sigmoid of its read logits.

Dims: T tokens (dynamic), S residual streams, D model dim, C = S * D (the
streams side by side). ``MODEL_DIMS`` lists the fixed dims of each model that
runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gated_residual_read_streams``).
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.gated_residual_read_streams import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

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
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record,
# verification/records/gated_residual_read_streams.json.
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


def native_gated_residual_read_streams(
    read_logits_TC: torch.Tensor, x_norm_TC: torch.Tensor, num_streams: int
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    read_TSD = read_logits_TC.sigmoid().unflatten(-1, (num_streams, -1))
    return (read_TSD * x_norm_TC.unflatten(-1, (num_streams, -1))).mean(-2)


def gated_residual_read_streams(
    read_logits_TC: torch.Tensor,
    x_norm_TC: torch.Tensor,
    num_streams: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Average the residual streams weighted by their sigmoid read gates.

    Args:
        read_logits_TC: The read gate logits, ``[T, C]`` (the up projection).
        x_norm_TC: The normalized residual streams, ``[T, C]``.
        num_streams: The number of residual streams S.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``mean_S(sigmoid(read_logits_TSD) * x_norm_TSD)``, ``[T, D]``,
        forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gated_residual_read_streams(
            read_logits_TC, x_norm_TC, num_streams
        )
    _NUMERICS[backend].check()
    (read_TD,) = _INDUCTOR_TRITON_REGION(read_logits_TC, x_norm_TC, num_streams)
    return read_TD
