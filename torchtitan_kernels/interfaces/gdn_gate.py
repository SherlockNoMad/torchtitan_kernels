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
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gdn_gate``).
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.gdn_gate import (
    REGION as _INDUCTOR_TRITON_REGION,
)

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

# The dtype each model keeps A_log_H and dt_bias_H in.
PARAM_DTYPES: dict[str, torch.dtype] = {
    model: torch.bfloat16
    if model in ("Qwen3.8-Flash-Next 125B-A6B-text", "Qwen4 35B-A3B")
    else torch.float32
    for model in MODEL_DIMS
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # The parameter gradients' sums over tokens add in Inductor's order; the
    # outputs and the gradients of a_TH and b_TH are per token.
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=False, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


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
        backend: ``"native"`` or ``"inductor_triton"``.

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
    g_TH, beta_TH = _INDUCTOR_TRITON_REGION(a_TH, b_TH, A_log_H, dt_bias_H)
    return g_TH, beta_TH
