# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Gated residual read streams: ``mean_S(sigmoid(read_logits_TSD) * x_norm_TSD)``.

Copies torchtitan's ``gated_residual`` local_compile region in Qwen3.8 Flash
Next (``qwen3_8_flash_next.model.GatedResidual.read_streams``), which Qwen4
reuses: the block input, the average of the normalized residual streams, each
weighted elementwise by the sigmoid of its read logits.

Dims: T tokens (dynamic), S residual streams, D model dim, C = S * D (the
streams side by side). ``MODEL_DIMS`` lists the fixed dims of each model that
runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gated_residual_read_streams``), with
      ATen's mean (its +0 start) and sigmoid backward (its product order)
      decomposed in the recipe, so bitwise with native.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/gated_residual_read_streams``) that round as native's
      bf16 ops do, with ATen's fp32 sigmoid bit for bit
      (``kernels/triton/exact_div.py``), its mean's +0 start (the mean of
      four -0 products is +0) and its sigmoid backward's product order
      (which shows in subnormal gradients). Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0. Inputs
      the kernels don't take (see ``kernels.covers``) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.gated_residual_read_streams import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.gated_residual_read_streams import (
    covers as _triton_covers,
    gated_residual_read_streams as _triton_gated_residual_read_streams,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B-text": {"S": 4, "D": 2560},
    "Qwen4 35B-A3B": {"S": 4, "D": 2048},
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


def native_gated_residual_read_streams(
    read_logits_TC: torch.Tensor, x_norm_TC: torch.Tensor, num_streams: int
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    read_TSD = read_logits_TC.sigmoid().unflatten(-1, (num_streams, -1))
    return (read_TSD * x_norm_TC.unflatten(-1, (num_streams, -1))).mean(-2)


def gated_residual_read_streams(
    read_logits_TC: torch.Tensor,
    x_norm_TC: torch.Tensor,
    num_streams: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Average the residual streams weighted by their sigmoid read gates.

    Args:
        read_logits_TC: The read gate logits, ``[T, C]`` (the up projection).
        x_norm_TC: The normalized residual streams, ``[T, C]``.
        num_streams: The number of residual streams S.
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        ``mean_S(sigmoid(read_logits_TSD) * x_norm_TSD)``, ``[T, D]``,
        forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gated_residual_read_streams(
            read_logits_TC, x_norm_TC, num_streams
        )
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        if not _triton_covers(read_logits_TC, x_norm_TC, num_streams):
            # Inputs the kernels don't take: native, which is bitwise with
            # itself.
            return native_gated_residual_read_streams(
                read_logits_TC, x_norm_TC, num_streams
            )
        return _triton_gated_residual_read_streams(
            read_logits_TC, x_norm_TC, num_streams
        )
    (read_TD,) = _INDUCTOR_TRITON_REGION(read_logits_TC, x_norm_TC, num_streams)
    return read_TD
