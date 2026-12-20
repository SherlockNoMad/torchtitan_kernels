# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 message combine: mix a previous-pass message into a stream with
tanh gates.

Implements torchtitan's ``inkling2_message_combine`` kernel override
(``inkling2.model._combine_message``, the end of ``Inkling2MessageGate``)::

    --override inkling2_message_combine:torchtitan_kernels.interfaces.inkling2_message_combine.inkling2_message_combine

::

    out = (1 - tanh(forget_TD)) * x_TD.float() + tanh(gain_TD) * message_TD.float()

Eager CUDA runs each op as its own fp32 kernel: ``tanh``, ``1 - t``, both
products and the sum, each rounded to fp32 (no FMA contraction across them),
and the output is fp32. Its backward runs autograd's formulas op by op: the
sum passes ``g`` to both products; the products' gradients are ``g`` times
the other factor; ``1 - t`` negates; ``tanh``'s is ATen's
``tanh_backward``, ``grad * (1 - t * t)`` with ``1 - t * t`` one fma. Each
input's gradient is in its dtype.

Call sites: Inkling 2 Mini's recurrent layers, on every pass but the first,
gate their query, key, value and MLP inputs with a message from the previous
pass. ``x_TD`` is the layer's fp32 block mix for that stream: a contiguous
``[T, D]``, or a slice of the ``[T, 3, D]`` mix of a full-attention layer's
query, key and value (rows 3 D apart). ``message_TD`` is a slice of the fp32
``[T, 4, D]`` message mix (rows 4 D apart). ``forget_TD`` and ``gain_TD`` are
the gate's fp32 projections, contiguous. Inkling 2 bans tensor and context
parallelism, and expert parallelism doesn't shard these tensors.

Dims: T tokens (dynamic), D model dim. ``MODEL_DIMS`` lists the fixed dims of
each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/inkling2_message_combine``): one
      kernel forward, one backward. Bitwise with native. Default: a kernel
      override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.inkling2_message_combine import (
    REGION as _INDUCTOR_TRITON_REGION,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#19,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor, unsharded (Inkling 2 bans TP and CP). Only
# Mini has message gates.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Inkling 2 2-mini": {"D": 2304},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.INDUCTOR_TRITON.value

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
# keeps it equal to the op's record, verification/records/inkling2_message_combine.json.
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


def native_inkling2_message_combine(
    x_TD: torch.Tensor,
    message_TD: torch.Tensor,
    forget_TD: torch.Tensor,
    gain_TD: torch.Tensor,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's
    ``_combine_message``."""
    return (1 - forget_TD.tanh()) * x_TD.float() + gain_TD.tanh() * message_TD.float()


def inkling2_message_combine(
    x_TD: torch.Tensor,
    message_TD: torch.Tensor,
    forget_TD: torch.Tensor,
    gain_TD: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Mix ``message_TD`` into ``x_TD`` with tanh gates, in fp32.

    Args:
        x_TD: The gated stream's block mix, ``[T, D]``.
        message_TD: The previous pass's message for that stream, ``[T, D]``.
        forget_TD: The forget gate's fp32 projection, ``[T, D]``.
        gain_TD: The message gate's fp32 projection, ``[T, D]``.
        backend: ``"inductor_triton"`` (default) or ``"native"``.

    Returns:
        ``(1 - tanh(forget_TD)) * x_TD + tanh(gain_TD) * message_TD``, fp32
        ``[T, D]``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_inkling2_message_combine(x_TD, message_TD, forget_TD, gain_TD)
    _NUMERICS[backend].check()
    (out_TD,) = _INDUCTOR_TRITON_REGION(x_TD, message_TD, forget_TD, gain_TD)
    return out_TD
