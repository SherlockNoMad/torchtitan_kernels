# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 RMSNorm: ``weight_D * x * rsqrt(mean(x^2, -1) + eps)`` in fp32.

Implements torchtitan's ``inkling2_rms_norm`` kernel override
(``inkling2.model._rms_norm``, which ``Inkling2RMSNorm.forward`` calls)::

    --override inkling2_rms_norm:torchtitan_kernels.interfaces.inkling2_rms_norm.inkling2_rms_norm

With ``xf = x_TD.float()``, over the last dim::

    out = weight_D * (xf * rsqrt(mean(xf * xf) + eps))

in fp32 (``weight_D`` is promoted), rounded once to ``x_TD``'s dtype. Eager
CUDA runs ``pow`` (``square``), then ``mean`` (ATen's row reduction: the sum
times ``fp32(T) / fp32(T * D)``, which is ``fp32(1 / D)`` unless ``T * D``
is inexact in fp32), ``add``, ``rsqrt`` and the two products. Its backward
sums ``grad * xf`` over D per row (the same row reduction) for the rsqrt's
gradient; ``x_TD``'s gradient is the product's term plus the square's, and
``weight_D``'s is ATen's sum over T of ``grad * xf * rstd``, cast to its
dtype.

Call sites, every ``Inkling2RMSNorm`` of both flavors: ``embed_norm`` on the
bf16 token embeddings, layer 0's ``attention_norm`` on ``embed_norm``'s bf16
output, and fp32 block mixes everywhere else (each layer's
``attention_norm`` and ``ffn_norm``, a full-attention layer's ``k_norm`` and
``v_norm``, the final ``norm``). An fp32 ``x_TD`` is a contiguous ``[T, D]``
(the only query of a ``[T, 1, D]`` mix, or Mini's message gate output), or a
slice of a full-attention layer's ``[T, 3, D]`` query, key and value mix
(rows 3 D apart) when the layer takes no message. ``weight_D`` is a
parameter: bf16 under FSDP's mixed precision, fp32 when autocast casts
instead (one device or DDP; the embeddings are fp32 then too). Inkling 2
bans tensor and context parallelism, and expert parallelism doesn't shard
these tensors.

Dims: T tokens (dynamic), D model dim. ``MODEL_DIMS`` lists the fixed dims of
each model that runs the op, per input layout.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#12,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor and input layout, unsharded (Inkling 2 bans TP
# and CP): an fp32 block mix ([T, D], contiguous), an fp32 query, key or value
# of a full-attention layer's [T, 3, D] mix, and the bf16 embeddings (and
# layer 0's input).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Inkling 2 2-small block mix": {"D": 4608},
    "Inkling 2 2-small full-attention q/k/v": {"D": 4608},
    "Inkling 2 2-small embeddings": {"D": 4608},
    "Inkling 2 2-mini block mix": {"D": 2304},
    "Inkling 2 2-mini full-attention q/k/v": {"D": 2304},
    "Inkling 2 2-mini embeddings": {"D": 2304},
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


def native_inkling2_rms_norm(
    x_TD: torch.Tensor, weight_D: torch.Tensor, eps: float
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's ``_rms_norm``."""
    return (weight_D * _normalize(x_TD, eps)).to(x_TD.dtype)


def inkling2_rms_norm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    eps: float,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """RMS-normalize ``x_TD`` over D in fp32, scale by ``weight_D``, cast back.

    Args:
        x_TD: The input, ``[T, D]``, fp32 or bf16.
        weight_D: The norm's weight, ``[D]``.
        eps: Added to the mean square before the reciprocal square root.
        backend: ``"native"``.

    Returns:
        ``weight_D * x_TD * rsqrt(mean(x_TD^2, -1) + eps)`` computed in fp32,
        in ``x_TD``'s shape and dtype, forward and backward, with the
        numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    return native_inkling2_rms_norm(x_TD, weight_D, eps)
