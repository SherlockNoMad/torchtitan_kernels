# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SiTU-GLU: ``beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)``, in fp32.

Here ``g`` and ``u`` are the gate and up projections upcast to fp32; without
``linear_beta``, the up projection is used as is. The result is cast back to
the input's dtype. Copies torchtitan's ``fused_binary_activation``
local_compile region with Kimi's ``SiTUGLU`` activation
(``torchtitan.models.common.activation.BinaryActivationFn.__call__`` and
``SiTUGLU._activation_fn``): the activation of a feed-forward's or experts'
fused gate-and-up projection, ``w13``. Every flavor that runs it uses
``beta = 4.0``, ``linear_beta = 25.0``.

Dims: T tokens or routed rows (dynamic), F hidden dim. ``MODEL_DIMS`` lists
the fixed dims of each model that runs the op; in an MoE model, one entry per
distinct F: ``dense`` (dense FFN layers), ``routed experts``, ``shared
experts``, or ``experts`` (every expert FFN, routed and shared if any).

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/situ_glu``), compiled for the
      flavors' ``beta`` and ``linear_beta`` (and for ``linear_beta=None``).
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.situ_glu import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Kimi K3 Kimi-K3 dense": {"F": 33792},
    "Kimi K3 Kimi-K3 routed experts": {"F": 3072},
    "Kimi K3 Kimi-K3 shared experts": {"F": 6144},
    "Kimi K3.1 Kimi-K3.1-Pro dense": {"F": 33792},
    "Kimi K3.1 Kimi-K3.1-Pro routed experts": {"F": 3072},
    "Kimi K3.1 Kimi-K3.1-Pro shared experts": {"F": 6144},
    "Inkling 2 2-small experts": {"F": 2304},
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
# keeps it equal to the op's record, verification/records/situ_glu.json.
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


def native_situ_glu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    beta: float,
    linear_beta: float | None,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    del offsets  # torchtitan's region computes every row, padding included.
    gate_TF, up_TF = gate_up_T2F.unbind(-2)
    input_dtype = gate_TF.dtype
    gate_TF = gate_TF.float()
    up_TF = up_TF.float()
    gate_TF = beta * torch.tanh(gate_TF / beta) * torch.sigmoid(gate_TF)
    if linear_beta is not None:
        up_TF = linear_beta * torch.tanh(up_TF / linear_beta)
    return (gate_TF * up_TF).to(input_dtype)


def situ_glu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    beta: float,
    linear_beta: float | None,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Kimi's SiTU-GLU of a fused gate-and-up projection, evaluated in fp32.

    Args:
        gate_up_T2F: ``w13``'s output, ``[T, 2, F]``: ``[:, 0]`` is the gate,
            ``[:, 1]`` the up projection.
        offsets: For routed experts, where each expert's rows end; rows past
            ``offsets[-1]`` are padding. Every backend, like torchtitan's
            region, computes every row and never reads it.
        beta: The gate's tanh bound.
        linear_beta: The up projection's tanh bound, or None to leave it
            unbounded.
        backend: ``"native"`` or ``"inductor_triton"`` (``beta=4.0`` with
            ``linear_beta`` 25.0 or None only).

    Returns:
        ``beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)``
        in fp32, cast to ``gate_up_T2F``'s dtype, ``[T, F]``, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs or scalars it doesn't
            support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_situ_glu(
            gate_up_T2F, offsets=offsets, beta=beta, linear_beta=linear_beta
        )
    _NUMERICS[backend].check()
    (out_TF,) = _INDUCTOR_TRITON_REGION(gate_up_T2F, beta=beta, linear_beta=linear_beta)
    return out_TF
