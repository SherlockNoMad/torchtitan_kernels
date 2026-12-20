# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Limited SwiGLU: ``silu(gate_TF.clamp(max=limit)) * up_TF.clamp(-limit, limit)``.

Copies torchtitan's ``fused_binary_activation`` local_compile region with the
``LimitedSwiGLU`` activation, DeepSeek-V4's ``swiglu_limit``
(``torchtitan.models.common.activation.BinaryActivationFn.__call__`` and
``LimitedSwiGLU._activation_fn``): the activation of the experts' fused
gate-and-up projection, ``w13``, with the gate clamped above and the up
projection on both sides. DeepSeek-V4's flavors use ``limit = 10.0``.

Dims: T routed rows or tokens (dynamic), F hidden dim. ``MODEL_DIMS`` lists
the fixed dims of each model that runs the op; ``experts``: every expert FFN,
routed and shared.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/limited_swiglu``), compiled for
      DeepSeek-V4's ``limit``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.limited_swiglu import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash experts": {"F": 2048},
    "DeepSeek-V4 deepseek_v4_pro experts": {"F": 3072},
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
# keeps it equal to the op's record, verification/records/limited_swiglu.json.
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


def native_limited_swiglu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    limit: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    del offsets  # torchtitan's region computes every row, padding included.
    gate_TF, up_TF = gate_up_T2F.unbind(-2)
    gate_TF = gate_TF.clamp(max=limit)
    up_TF = up_TF.clamp(min=-limit, max=limit)
    return torch.nn.functional.silu(gate_TF) * up_TF


def limited_swiglu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    limit: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """SwiGLU of a fused gate-and-up projection, with clamped inputs.

    Args:
        gate_up_T2F: ``w13``'s output, ``[T, 2, F]``: ``[:, 0]`` is the gate,
            ``[:, 1]`` the up projection.
        offsets: For routed experts, where each expert's rows end; rows past
            ``offsets[-1]`` are padding. Every backend, like torchtitan's
            region, computes every row and never reads it.
        limit: The gate's upper bound and the up projection's bound.
        backend: ``"native"`` or ``"inductor_triton"`` (DeepSeek-V4's
            ``limit=10.0`` only).

    Returns:
        ``silu(gate_TF.clamp(max=limit)) * up_TF.clamp(-limit, limit)``,
        ``[T, F]``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs or scalars it doesn't
            support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_limited_swiglu(gate_up_T2F, offsets=offsets, limit=limit)
    _NUMERICS[backend].check()
    (out_TF,) = _INDUCTOR_TRITON_REGION(gate_up_T2F, limit=limit)
    return out_TF
