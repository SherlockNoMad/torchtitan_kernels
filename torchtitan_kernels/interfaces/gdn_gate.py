# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GDN gates: ``g_TH = -exp(A_log_H) * softplus(a_TH + dt_bias_H)``, ``beta_TH = sigmoid(b_TH)``.

Copies torchtitan's ``gdn_gate`` local_compile region
(``torchtitan.models.common.attention.gdn.InnerGDN._compute_gdn_gates``): each
token's per-head decay ``g_TH``, computed in fp32, and its update gate
``beta_TH``, in ``b_TH``'s dtype.

``A_log_H`` and ``dt_bias_H`` are parameters: fp32 in Qwen3.5, Qwen3.6 and
Qwen3.8 (kept in fp32 under mixed precision), bf16 in Qwen3.8-Flash-Next and
Qwen4. Their gradients sum over tokens.

Dims: T tokens (dynamic), H value heads. ``MODEL_DIMS`` lists the fixed dims
of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels (``kernels/triton/gdn_gate``) with
      ATen's elementwise math and, for the parameters' gradients, the order
      of ATen's reduction over tokens. Bitwise with native on GB300 (sm_103)
      with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or
      GPUs can change native's order. Nothing checks the target at run time.
      Inputs the kernels don't take (other dtypes or layouts, one head, no
      tokens) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.gdn_gate import (
    covers as _triton_covers,
    gdn_gate as _triton_gdn_gate,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, including observed tensor-parallel cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 0.8B": {"H": 16},
    "Qwen3.5 2B": {"H": 16},
    "Qwen3.5 4B": {"H": 32},
    "Qwen3.5 9B": {"H": 32},
    "Qwen3.5 27B": {"H": 48},
    "Qwen3.5 35B-A3B": {"H": 32},
    "Qwen3.5 122B-A10B": {"H": 64},
    "Qwen3.5 397B-A17B": {"H": 64},
    "Qwen3.6 27B": {"H": 48},
    "Qwen3.6 27B (TP4)": {"H": 12},
    "Qwen3.6 35B-A3B": {"H": 32},
    "Qwen3.6 35B-A3B (TP2)": {"H": 16},
    "Qwen3.8 27B": {"H": 48},
    "Qwen3.8 27B (TP4)": {"H": 12},
    "Qwen3.8 2.4T-A95B": {"H": 128},
    "Qwen3.8 2.4T-A95B (TP4)": {"H": 32},
    "Qwen3.8-Flash-Next 125B-A6B-text": {"H": 48},
    "Qwen4 35B-A3B": {"H": 32},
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
# keeps it equal to the op's record, verification/records/gdn_gate.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _column_partial_kernel (backward at
    # Qwen3.5 0.8B @ 1 tokens): ptxv can't check it: error: Error: sass 0x01c0: FFMA2
    # operand R12.F32x2.HI_LO.NP not modeled `FADD2 R8, -R12.F32x2.HI_LO.NP,
    # -R8.F32x2.HI_LO.NP`
    Backend.TRITON.value: Safety(
        memory_safe=False,
        race_free=False,
        terminates=False,
        initialized=False,
        schedule_deterministic=False,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


def native_gdn_gate(
    a_TH: torch.Tensor,
    b_TH: torch.Tensor,
    A_log_H: torch.Tensor,
    dt_bias_H: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    g_TH = -torch.exp(A_log_H.float()) * torch.nn.functional.softplus(
        a_TH.float() + dt_bias_H
    )
    beta_TH = torch.sigmoid(b_TH)
    return g_TH, beta_TH


def gdn_gate(
    a_TH: torch.Tensor,
    b_TH: torch.Tensor,
    A_log_H: torch.Tensor,
    dt_bias_H: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GDN's per-token, per-head decay and update gate.

    Args:
        a_TH: The decay projection, ``[T, H]``.
        b_TH: The update-gate projection, ``[T, H]``.
        A_log_H: The log decay rate per head, ``[H]``.
        dt_bias_H: The decay bias per head, ``[H]``.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(g_TH, beta_TH)``: ``-exp(A_log_H) * softplus(a_TH + dt_bias_H)`` in
        fp32 and ``sigmoid(b_TH)`` in ``b_TH``'s dtype, forward and backward,
        with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gdn_gate(a_TH, b_TH, A_log_H, dt_bias_H)
    _NUMERICS[backend].check()
    if not _triton_covers(a_TH, b_TH, A_log_H, dt_bias_H):
        # Inputs the kernels don't take (no model's): native, which is
        # bitwise with itself.
        return native_gdn_gate(a_TH, b_TH, A_log_H, dt_bias_H)
    return _triton_gdn_gate(a_TH, b_TH, A_log_H, dt_bias_H)
