# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention output gate with a flat gate: ``out.flatten(-2) * sigmoid(gate)``.

Copies torchtitan's ``attn_output_gate`` local_compile region in Kimi K3
(``KimiMLAAttention._apply_output_gate``, which Kimi K3.1's
``KimiDSAAttention`` inherits), where the gate is a dense ``[T, H * V]``
projection rather than per-head (compare ``attn_output_gate``).

Dims: T tokens (dynamic), H heads, V value head dim. ``MODEL_DIMS`` lists the
fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/attn_output_gate_flat``).
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.attn_output_gate_flat import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Kimi K3 Kimi-K3": {"H": 96, "V": 128},
    "Kimi K3.1 Kimi-K3.1-Pro": {"H": 96, "V": 128},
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
# keeps it equal to the op's record, verification/records/attn_output_gate_flat.json.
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
    if backend == Backend.NATIVE.value:
        return native_attn_output_gate_flat(out_THV, gate_TD)
    _NUMERICS[backend].check()
    (out_TD,) = _INDUCTOR_TRITON_REGION(out_THV, gate_TD)
    return out_TD
