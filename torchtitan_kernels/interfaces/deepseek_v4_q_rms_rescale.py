# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 query RMS rescale: ``q * rsqrt(mean(q * q, -1) + eps)``.

Copies torchtitan's ``deepseek_v4_q_rms_rescale`` kernel override point
(``torchtitan.models.deepseek_v4.attention._q_rms_rescale``): each query head
of the ``wq_b`` projection's output scaled to unit RMS over the head dim,
before the rope split. There is no weight, and every op runs in ``q``'s dtype
(bf16 in mixed-precision training): ``q * q``, its mean over D (ATen sums in
fp32 and rounds once), ``+ eps``, ``rsqrt`` and the final multiply each round
to bf16. The backward is autograd's, each op rounding to bf16 the same way.

Dims: T tokens (dynamic), H the rank-local query heads, D the head dim (the
reduced dim). ``MODEL_DIMS`` lists the fixed dims of each model that runs
the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/deepseek_v4_q_rms_rescale``), one pass each way, that
      sum over D in the order of ATen's reduction and round every step to
      bf16 where native's ops do. Bitwise with native on GB300 (sm_103) with
      torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs
      can change native's order. Nothing checks the target at run time.
      Inputs the kernels don't take raise ``ValueError``. Default: a kernel
      override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.deepseek_v4_q_rms_rescale import (
    deepseek_v4_q_rms_rescale as _triton_deepseek_v4_q_rms_rescale,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#14,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor, unsharded (TP 1: DeepSeek-V4's recipes, its
# DistMuon optimizer among them, run without tensor parallelism). H is the
# local query heads, so TP divides it.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"H": 64, "D": 512},
    "DeepSeek-V4 deepseek_v4_pro": {"H": 128, "D": 512},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # Batch invariant: ATen's row sum picks its order from the row count only
    # below 16 rows, and T * H is at least 64 rows at every model's heads.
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
# keeps it equal to the op's record,
# verification/records/deepseek_v4_q_rms_rescale.json.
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


def native_deepseek_v4_q_rms_rescale(
    q_THD: torch.Tensor, *, eps: float
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    return q_THD * torch.rsqrt(q_THD.square().mean(-1, keepdim=True) + eps)


def deepseek_v4_q_rms_rescale(
    q_THD: torch.Tensor,
    *,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Rescale each query head of ``q_THD`` to unit RMS over its head dim.

    Args:
        q_THD: The queries, ``[T, H, D]`` (rank-local heads), bf16 in
            mixed-precision training.
        eps: Added to the mean square; DeepSeek-V4's ``norm_eps``.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``q * rsqrt(mean(q * q, -1) + eps)``, ``[T, H, D]`` in ``q_THD``'s
        dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_deepseek_v4_q_rms_rescale(q_THD, eps=eps)
    _NUMERICS[backend].check()
    return _triton_deepseek_v4_q_rms_rescale(q_THD, eps=eps)
