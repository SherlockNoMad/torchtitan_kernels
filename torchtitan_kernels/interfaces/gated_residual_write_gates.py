# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gated residual write gates: ``2 * sigmoid(inject / num_streams)``.

Copies torchtitan's ``gated_residual`` local_compile region in Qwen3.8 Flash
Next (``GatedResidual.write_gates``): the per-stream gates, in (0, 2), that
scale a block's update as it is written to each residual stream.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gated_residual_write_gates``). Default.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.gated_residual_write_gates import (
    REGION as _INDUCTOR_TRITON_REGION,
)


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.INDUCTOR_TRITON.value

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


def native_gated_residual_write_gates(
    inject_TS: torch.Tensor, num_streams: int
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    return 2 * (inject_TS / num_streams).sigmoid()


def gated_residual_write_gates(
    inject_TS: torch.Tensor,
    num_streams: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Per-stream write gates in (0, 2).

    Args:
        inject_TS: The write gate logits, ``[T, S]`` (S: the streams).
        num_streams: The number of residual streams.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``2 * sigmoid(inject_TS / num_streams)``, ``[T, S]``, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs (including
            ``num_streams``) it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gated_residual_write_gates(inject_TS, num_streams)
    _NUMERICS[backend].check()
    (write_TS,) = _INDUCTOR_TRITON_REGION(inject_TS, num_streams=num_streams)
    return write_TS
