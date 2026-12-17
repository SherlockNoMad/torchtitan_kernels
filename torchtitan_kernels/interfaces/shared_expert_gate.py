# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared expert gate: ``sigmoid(gate_T1) * out_TD``.

Copies torchtitan's ``shared_expert_gate`` local_compile region in Qwen3.5
(``qwen3_5.moe.sigmoid_gate``): each token's shared-expert output, scaled by
the sigmoid of its gate.

Dims: T tokens (dynamic), D model dim. ``MODEL_DIMS`` lists the fixed dims of
each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/shared_expert_gate``).
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.shared_expert_gate import (
    REGION as _INDUCTOR_TRITON_REGION,
)

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 35B-A3B": {"D": 2048},
    "Qwen3.5 122B-A10B": {"D": 3072},
    "Qwen3.5 397B-A17B": {"D": 4096},
    "Qwen3.6 35B-A3B": {"D": 2048},
    "Qwen3.8 2.4T-A95B": {"D": 8192},
    "Qwen3.8 Flash Next 125B-A6B": {"D": 2560},
    "Qwen4 35B-A3B": {"D": 2048},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # The gate gradient sums each token's D products in Inductor's order, not
    # eager's; per token, with a fixed launch config.
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=False, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_shared_expert_gate(
    gate_T1: torch.Tensor, out_TD: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    return torch.sigmoid(gate_T1) * out_TD


def shared_expert_gate(
    gate_T1: torch.Tensor,
    out_TD: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Scale each token's shared-expert output by the sigmoid of its gate.

    Args:
        gate_T1: The gate logits, ``[T, 1]``.
        out_TD: The shared expert's output, ``[T, D]``.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``sigmoid(gate_T1) * out_TD``, ``[T, D]``, forward and backward, with
        the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_shared_expert_gate(gate_T1, out_TD)
    _NUMERICS[backend].check()
    (gated_TD,) = _INDUCTOR_TRITON_REGION(gate_T1, out_TD)
    return gated_TD
