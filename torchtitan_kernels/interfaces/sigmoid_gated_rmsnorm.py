# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sigmoid-gated RMSNorm: ``rms_norm(x_THV, weight_V) * sigmoid(gate_THV)``.

Copies torchtitan's ``gated_rmsnorm`` local_compile region
(``models.common.norm.GatedRMSNorm.forward``) with the sigmoid activation, as
Kimi K3's KDA runs it on each value head of its output (``output_norm``):
RMSNorm over the head dim with the weight, times the sigmoid of the gate, all
in fp32, cast back to ``x``'s dtype. ``silu_gated_rmsnorm`` is the same region
with the SiLU activation.

Dims: T tokens (dynamic), H value heads, V value head dim (normalized).
``MODEL_DIMS`` lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/sigmoid_gated_rmsnorm``), one pass each way for
      V = 128, that add in the order of native's RMSNorm, torch's fused
      CuTe-DSL kernel (``torch._native``), and round the gating as ATen does.
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132, nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Inputs the kernels don't take run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.sigmoid_gated_rmsnorm import (
    covers as _triton_covers,
    sigmoid_gated_rmsnorm as _triton_sigmoid_gated_rmsnorm,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1): KDA's output_norm. The
# multimodal flavors share the text decoder's dims.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Kimi K3 Kimi-K3": {"H": 96, "V": 128},
    "Kimi K3.1 Kimi-K3.1-Pro": {"H": 96, "V": 128},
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
# keeps it equal to the op's record, verification/records/sigmoid_gated_rmsnorm.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: reduce_rows_kernel (backward at
    # Kimi K3 Kimi-K3 @ 1 tokens): ptxv can't check it: error: Error: sass 0x0fa0: FFMA2
    # operand R4.F32x2.HI_LO.NP not modeled `FADD2 R6, -R4.F32x2.HI_LO.NP,
    # R6.F32x2.HI_LO`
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


def native_sigmoid_gated_rmsnorm(
    x_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    weight_V: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    input_dtype = x_THV.dtype
    normalized_THV = torch.nn.functional.rms_norm(
        x_THV.float(), (x_THV.shape[-1],), weight_V.float(), eps
    )
    return (normalized_THV * torch.sigmoid(gate_THV.float())).to(input_dtype)


def sigmoid_gated_rmsnorm(
    x_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    weight_V: torch.Tensor,
    *,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """RMSNorm each head of ``x_THV`` and gate it by ``sigmoid(gate_THV)``.

    Args:
        x_THV: The input, ``[T, H, V]``.
        gate_THV: The gate logits, ``[T, H, V]``.
        weight_V: The norm weight, ``[V]``.
        eps: The RMSNorm epsilon.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``rms_norm(x_THV, weight_V) * sigmoid(gate_THV)``, ``[T, H, V]`` in
        ``x_THV``'s dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_sigmoid_gated_rmsnorm(x_THV, gate_THV, weight_V, eps=eps)
    _NUMERICS[backend].check()
    if not _triton_covers(x_THV, gate_THV, weight_V):
        # Inputs the kernels don't take: native, which is bitwise with itself.
        return native_sigmoid_gated_rmsnorm(x_THV, gate_THV, weight_V, eps=eps)
    return _triton_sigmoid_gated_rmsnorm(x_THV, gate_THV, weight_V, eps=eps)
