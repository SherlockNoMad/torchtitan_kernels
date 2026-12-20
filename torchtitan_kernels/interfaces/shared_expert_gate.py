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
    - TRITON: hand-written Triton kernels (``kernels/triton/shared_expert_gate``),
      one pass each way, with ATen's elementwise math and, for the gate's
      gradient, the order of ATen's sum over D. Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other
      builds can change native's order. Nothing checks the target at run time.
      Inputs the kernels don't take run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.shared_expert_gate import (
    covers as _triton_covers,
    shared_expert_gate as _triton_shared_expert_gate,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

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
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Bitwise on the target above.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/shared_expert_gate.json.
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
        backend: ``"native"`` or ``"triton"``.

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
    if not _triton_covers(gate_T1, out_TD):
        # Inputs the kernels don't take (no model's): native, which is
        # bitwise with itself.
        return native_shared_expert_gate(gate_T1, out_TD)
    return _triton_shared_expert_gate(gate_T1, out_TD)
