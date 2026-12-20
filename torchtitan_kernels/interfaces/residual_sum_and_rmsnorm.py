# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Residual sum and RMSNorm: ``h = residual + delta``, ``(h, rms_norm(h, weight))``.

Copies torchtitan's ``residual_sum_and_norm`` local_compile region
(``models.common.norm.residual_sum_and_norm``) with the ``RMSNorm`` module
(``nn.RMSNorm``, ``F.rms_norm`` with its weight) that Llama 3, Qwen3,
DeepSeek-V3, Kimi K2.7 and gpt-oss pass as ``ffn_norm``: the attention output
added to the residual stream, and that sum normalized for the feed-forward.
The norm module becomes its weight and eps.

Dims: T tokens (dynamic), D model dim. ``MODEL_DIMS`` lists the fixed dims of
each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/residual_sum_and_rmsnorm``): the sum and the norm in
      one pass forward, and the input and weight gradients in one persistent
      pass backward, in the order of torch's fused RMSNorm that native runs.
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take (other dtypes, layouts or D) raise.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.residual_sum_and_rmsnorm import (
    residual_sum_and_rmsnorm as _triton_residual_sum_and_rmsnorm,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1). DeepSeek-V3's MTP blocks, when
# enabled, copy their flavor's ffn_norm.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Llama 3 1B": {"D": 2048},
    "Llama 3 3B": {"D": 3072},
    "Llama 3 8B": {"D": 4096},
    "Llama 3 70B": {"D": 8192},
    "Llama 3 405B": {"D": 16384},
    "Qwen3 0.6B": {"D": 1024},
    "Qwen3 1.7B": {"D": 2048},
    "Qwen3 4B": {"D": 2560},
    "Qwen3 8B": {"D": 4096},
    "Qwen3 14B": {"D": 5120},
    "Qwen3 32B": {"D": 5120},
    "Qwen3 30B-A3B": {"D": 2048},
    "Qwen3 235B-A22B": {"D": 4096},
    "DeepSeek-V3 16B": {"D": 2048},
    "DeepSeek-V3 236B": {"D": 5120},
    "DeepSeek-V3 671B": {"D": 7168},
    "Kimi K2.7 moonlight-16B-A3B": {"D": 2048},
    "Kimi K2.7 Kimi-VL-A3B": {"D": 2048},
    "Kimi K2.7 Kimi-K2.5": {"D": 7168},
    "gpt-oss 20b": {"D": 2880},
    "gpt-oss 120b": {"D": 2880},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Bitwise on the target above. Each row is computed alone; only the
    # weight gradient sums over rows, as native's does.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/residual_sum_and_rmsnorm.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: reduce_rows_kernel (backward at
    # Qwen3 0.6B @ 129 tokens): ptxv can't check it: error: Error: sass 0x0fa0: FFMA2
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


def native_residual_sum_and_rmsnorm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    h_TD = residual_TD + delta_TD
    return h_TD, torch.nn.functional.rms_norm(h_TD, (h_TD.shape[-1],), weight_D, eps)


def residual_sum_and_rmsnorm(
    residual_TD: torch.Tensor,
    delta_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add ``delta_TD`` to the residual stream and RMSNorm the sum.

    Args:
        residual_TD: The residual stream, ``[T, D]``.
        delta_TD: The block's output to add, ``[T, D]``.
        weight_D: The norm weight, ``[D]``, in the inputs' dtype.
        eps: The RMSNorm epsilon.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(h_TD, rms_norm(h_TD, weight_D))`` with ``h_TD = residual_TD +
        delta_TD``, both ``[T, D]``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_residual_sum_and_rmsnorm(residual_TD, delta_TD, weight_D, eps=eps)
    _NUMERICS[backend].check()
    return _triton_residual_sum_and_rmsnorm(residual_TD, delta_TD, weight_D, eps=eps)
