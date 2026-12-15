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
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B": {"R": 320},
    "Qwen4-MoE 35B-A3B": {"R": 256},
}


class Backend(enum.Enum):
    NATIVE = "native"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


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
        backend: ``"native"``.

    Returns:
        ``silu(down_TR / num_streams)``, ``[T, R]``, forward and backward, with
        the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    return native_gated_residual_mix_activation(down_TR, num_streams)
