# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gated residual mix activation: ``silu(down / num_streams)``.

Copies torchtitan's ``gated_residual`` local_compile region in Qwen3.8 Flash
Next (``GatedResidual.mix_activation``; Qwen4-MoE reuses the module): the
activation applied to the low-rank down projection of the normalized residual
streams.

Dims: T tokens (dynamic), R mixing rank (``hc_rank``). ``MODEL_DIMS`` lists
the fixed dims of each model that runs the op. ``num_streams`` is a scalar,
4 in every flavor.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gated_residual_mix_activation``),
      compiled for ``num_streams=4``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.gated_residual_mix_activation import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B": {"R": 320},
    "Qwen4-MoE 35B-A3B": {"R": 256},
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
# verification/records/gated_residual_mix_activation.json.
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


def native_gated_residual_mix_activation(
    down_TR: torch.Tensor, num_streams: int
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    return torch.nn.functional.silu(down_TR / num_streams)


def gated_residual_mix_activation(
    down_TR: torch.Tensor,
    num_streams: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """SiLU of the down projection scaled by ``1 / num_streams``.

    Args:
        down_TR: The down projection, ``[T, R]`` (R: the mixing rank).
        num_streams: The number of residual streams.
        backend: ``"native"`` or ``"inductor_triton"`` (``num_streams=4``
            only).

    Returns:
        ``silu(down_TR / num_streams)``, ``[T, R]``, forward and backward, with
        the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs or scalars it doesn't
            support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gated_residual_mix_activation(down_TR, num_streams)
    _NUMERICS[backend].check()
    (out_TR,) = _INDUCTOR_TRITON_REGION(down_TR, num_streams)
    return out_TR
