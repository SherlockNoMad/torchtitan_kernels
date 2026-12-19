# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 message gate input: two RMS-normalized rows, concatenated.

Implements torchtitan's ``inkling2_message_gate_input`` kernel override
(``inkling2.model._message_gate_input``, the input of
``Inkling2MessageGate``'s down projection)::

    --override inkling2_message_gate_input:torchtitan_kernels.interfaces.inkling2_message_gate_input.inkling2_message_gate_input

With ``xf = x_TD.float()`` and ``mf = message_TD.float()``::

    out = cat(xf * rsqrt(mean(xf * xf) + eps), mf * rsqrt(mean(mf * mf) + eps))

over the last dim, in fp32, rounded once to ``dtype``. Eager CUDA runs
``pow``, then ``mean`` (ATen's row reduction: the sum times
``fp32(T) / fp32(T * D)``, which is ``fp32(1 / D)`` unless ``T * D`` is
inexact in fp32), ``add`` and ``rsqrt``. Its backward sums ``grad * x`` over
D per row (the same row reduction) for the rsqrt's gradient and returns each
input's gradient in its dtype.

Call sites: Inkling 2 Mini's recurrent layers, on every pass but the first,
gate their query, key, value and MLP inputs with a message from the previous
pass. ``x_TD`` is the layer's fp32 block mix for that stream: a contiguous
``[T, D]``, or a slice of the ``[T, 3, D]`` mix of a full-attention layer's
query, key and value (rows 3 D apart). ``message_TD`` is a slice of the fp32
``[T, 4, D]`` message mix (rows 4 D apart). ``dtype`` is the down
projection's weight dtype: bf16 under FSDP's mixed precision, fp32 when
autocast casts instead (one device or DDP). Inkling 2 bans tensor and context
parallelism, and expert parallelism doesn't shard these tensors.

Dims: T tokens (dynamic), D model dim. ``MODEL_DIMS`` lists the fixed dims of
each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics

# Fixed dims per model flavor, unsharded (Inkling 2 bans TP and CP). Only
# Mini has message gates.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Inkling 2 2-mini": {"D": 2304},
}


class Backend(enum.Enum):
    NATIVE = "native"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

# Not batch invariant: below 16 tokens, eager's fp32 sums over D spread a row
# over more lanes and add in another order.
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def _normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def native_inkling2_message_gate_input(
    x_TD: torch.Tensor, message_TD: torch.Tensor, *, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's
    ``_message_gate_input``."""
    return torch.cat((_normalize(x_TD, eps), _normalize(message_TD, eps)), -1).to(dtype)


def inkling2_message_gate_input(
    x_TD: torch.Tensor,
    message_TD: torch.Tensor,
    *,
    eps: float,
    dtype: torch.dtype,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """RMS-normalize ``x_TD`` and ``message_TD``, concatenate, cast to ``dtype``.

    Args:
        x_TD: The gated stream's block mix, ``[T, D]``.
        message_TD: The previous pass's message for that stream, ``[T, D]``.
        eps: Added to each mean square before the reciprocal square root.
        dtype: The output's dtype (the down projection's weight dtype).
        backend: ``"native"``.

    Returns:
        The normalized ``x_TD`` and ``message_TD`` side by side, ``[T, 2 D]``
        in ``dtype``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    return native_inkling2_message_gate_input(x_TD, message_TD, eps=eps, dtype=dtype)
