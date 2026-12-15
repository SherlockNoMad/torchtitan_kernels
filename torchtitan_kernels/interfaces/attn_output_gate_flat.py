# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention output gate with a flat gate: ``out.flatten(-2) * sigmoid(gate)``.

Copies torchtitan's ``attn_output_gate`` local_compile region in Kimi K3
(``KimiK3Attention._apply_output_gate``), where the gate is a dense
``[T, H * V]`` projection rather than per-head (compare ``attn_output_gate``).

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/attn_output_gate_flat``). Default.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.attn_output_gate_flat import (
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


def native_attn_output_gate_flat(
    out_THV: torch.Tensor, gate_TD: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's Kimi K3 region."""
    return out_THV.flatten(-2) * torch.sigmoid(gate_TD)


def attn_output_gate_flat(
    out_THV: torch.Tensor,
    gate_TD: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Gate the attention output, flattening heads into the feature dim.

    Args:
        out_THV: The inner attention output, ``[T, H, V]``.
        gate_TD: The output gate, ``[T, H * V]``.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``out_THV.flatten(-2) * sigmoid(gate_TD)``, ``[T, H * V]``, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    _NUMERICS[backend].check()
    if backend == Backend.NATIVE.value:
        return native_attn_output_gate_flat(out_THV, gate_TD)
    (out_TD,) = _INDUCTOR_TRITON_REGION(out_THV, gate_TD)
    return out_TD
