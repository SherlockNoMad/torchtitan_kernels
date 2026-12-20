# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Clamped SwiGLU: ``s * (up_TF.clamp(-limit, limit) + 1)``, ``s = g * sigmoid(alpha * g)``.

Here ``g = gate_TF.clamp(max=limit)``. Copies torchtitan's
``fused_binary_activation`` local_compile region with the ``ClampedSwiGLU``
activation, gpt-oss's
(``torchtitan.models.common.activation.BinaryActivationFn.__call__`` and
``ClampedSwiGLU._activation_fn``): the activation of the experts' fused
gate-and-up projection, ``w13``. The result is ``addcmul(s, s, up)``. gpt-oss's
flavors use ``alpha = 1.702``, ``limit = 7.0``.

Dims: T routed rows (dynamic), F hidden dim. ``MODEL_DIMS`` lists the fixed
dims of each model that runs the op; ``experts``: the routed experts.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/clamped_swiglu``), compiled for
      gpt-oss's ``alpha`` and ``limit``.
    - TRITON: hand-written Triton kernels (``kernels/triton/clamped_swiglu``),
      bitwise with native for any ``alpha`` and ``limit``.

Example:
    >>> kw = dict(alpha=1.702, limit=7.0)
    >>> out_TF = clamped_swiglu(gate_up_T2F, **kw, backend="inductor_triton")
    >>> ref_TF = clamped_swiglu(gate_up_T2F, **kw)  # native, the default
    >>> assert torch.equal(out_TF, ref_TF)  # INDUCTOR_TRITON declares is_bitwise
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.clamped_swiglu import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.clamped_swiglu import (
    clamped_swiglu as _triton_clamped_swiglu,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "gpt-oss 20b experts": {"F": 2880},
    "gpt-oss 120b experts": {"F": 2880},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/clamped_swiglu.json.
_SAFETY: dict[str, Safety] = {
    Backend.INDUCTOR_TRITON.value: Safety(
        memory_safe=True,
        race_free=True,
        terminates=True,
        initialized=True,
        schedule_deterministic=True,
    ),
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


def native_clamped_swiglu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    del offsets  # torchtitan's region computes every row, padding included.
    gate_TF, up_TF = gate_up_T2F.unbind(-2)
    gate_TF = gate_TF.clamp(max=limit)
    up_TF = up_TF.clamp(min=-limit, max=limit)
    silu_TF = gate_TF * torch.sigmoid(alpha * gate_TF)
    return torch.addcmul(silu_TF, silu_TF, up_TF)


def clamped_swiglu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    alpha: float,
    limit: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """gpt-oss's clamped SwiGLU of a fused gate-and-up projection.

    Args:
        gate_up_T2F: ``w13``'s output, ``[T, 2, F]``: ``[:, 0]`` is the gate,
            ``[:, 1]`` the up projection.
        offsets: For routed experts, where each expert's rows end; rows past
            ``offsets[-1]`` are padding. Every backend, like torchtitan's
            region, computes every row and never reads it.
        alpha: The sigmoid's scale.
        limit: The gate's upper bound and the up projection's bound.
        backend: ``"native"``, ``"inductor_triton"`` (gpt-oss's
            ``alpha=1.702``, ``limit=7.0`` only) or ``"triton"``.

    Returns:
        ``s + s * up_TF.clamp(-limit, limit)`` with
        ``s = g * sigmoid(alpha * g)``, ``g = gate_TF.clamp(max=limit)``,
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
        return native_clamped_swiglu(
            gate_up_T2F, offsets=offsets, alpha=alpha, limit=limit
        )
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        return _triton_clamped_swiglu(gate_up_T2F, alpha=alpha, limit=limit)
    (out_TF,) = _INDUCTOR_TRITON_REGION(gate_up_T2F, alpha=alpha, limit=limit)
    return out_TF
