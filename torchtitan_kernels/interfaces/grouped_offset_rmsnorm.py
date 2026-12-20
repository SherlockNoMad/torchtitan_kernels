# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Grouped offset RMSNorm: ``rms_norm(x_TSD) * (1 + weight_C)``, per group.

Copies torchtitan's ``offset_rmsnorm`` local_compile region in Qwen3.8 Flash
Next (``qwen3_8_flash_next.norm.GroupedOffsetRMSNorm.forward``): each token's
``C = S * D`` channels hold S residual streams of D features; each stream is
RMS-normalized on its own (``F.rms_norm`` in fp32, no weight), then every
channel is scaled by ``1 + weight`` and the result cast back to ``x``'s dtype.

Dims: T tokens (dynamic), S groups (residual streams), D group size,
C = S * D channels. ``MODEL_DIMS`` lists the fixed dims of each model that runs
the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/grouped_offset_rmsnorm``) that add in the order of
      native's fp32 RMSNorm, torch's fused CuTe-DSL kernel (``torch._native``).
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132, nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Inputs the kernels don't take (other dtypes,
      layouts or group sizes, no tokens) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.grouped_offset_rmsnorm import (
    covers as _triton_covers,
    grouped_offset_rmsnorm as _triton_grouped_offset_rmsnorm,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1). Every use has the same dims: the
# gated residuals' hc_norm and the PLE layer's norm_key, norm_query and
# norm_conv. The flavors are those of the text decoder, which the multimodal
# flavors share.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B hc_norm/norm_key/norm_query/norm_conv": {
        "S": 4,
        "D": 2560,
    },
    "Qwen4 35B-A3B hc_norm/norm_key/norm_query/norm_conv": {"S": 4, "D": 2048},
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
# keeps it equal to the op's record, verification/records/grouped_offset_rmsnorm.json.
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


def native_grouped_offset_rmsnorm(
    x_TC: torch.Tensor, weight_C: torch.Tensor, *, group_size: int, eps: float
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    x_TSD = x_TC.unflatten(-1, (-1, group_size)).float()
    normed_TSD = torch.nn.functional.rms_norm(x_TSD, (group_size,), None, eps)
    return (normed_TSD.flatten(-2) * (1 + weight_C.float())).to(x_TC.dtype)


def grouped_offset_rmsnorm(
    x_TC: torch.Tensor,
    weight_C: torch.Tensor,
    *,
    group_size: int,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """RMSNorm over each group of ``group_size`` channels, scaled by ``1 + weight_C``.

    Args:
        x_TC: The input, ``[T, C]``, ``C`` a multiple of ``group_size``.
        weight_C: The offset weight, ``[C]``.
        group_size: The channels each RMSNorm reduces over (D).
        eps: Added to the mean square before the reciprocal square root.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``rms_norm(x_TSD).flatten(-2) * (1 + weight_C)``, ``[T, C]`` in
        ``x_TC``'s dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_grouped_offset_rmsnorm(
            x_TC, weight_C, group_size=group_size, eps=eps
        )
    _NUMERICS[backend].check()
    if not _triton_covers(x_TC, weight_C, group_size):
        # Inputs the kernels don't take (no model's): native, which is
        # bitwise with itself.
        return native_grouped_offset_rmsnorm(
            x_TC, weight_C, group_size=group_size, eps=eps
        )
    return _triton_grouped_offset_rmsnorm(
        x_TC, weight_C, group_size=group_size, eps=eps
    )
