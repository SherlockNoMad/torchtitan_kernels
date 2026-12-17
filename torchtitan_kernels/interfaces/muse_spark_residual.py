# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark norm-preserving residual: ``alpha_1D * stream_TD + beta_1D * branch_TD``.

With ``s = fp32(gate_D) / temperature``: ``beta = sigmoid(s)``,
``alpha = sqrt(max(sigmoid(-s) * (1 + beta), eps))``. The branch is cast to
the stream's dtype, and so is the result.

Copies torchtitan's ``muse_spark_residual`` local_compile region
(``torchtitan.models.muse_spark.model.MuseSparkNormPreservingResidualConnection.forward``
and ``_coefficients``): each block's attention and feed-forward residual
connection. The stream is fp32 (``residual_dtype``), the branch bf16, and the
gate a bf16 parameter under mixed precision. Muse Spark 816B-A42B uses
``temperature = 0.3``, ``eps = 1e-3``. The gate's gradient sums over tokens.

Dims: T tokens (dynamic), D model dim. ``MODEL_DIMS`` lists the fixed dims of
each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/muse_spark_residual``), compiled for
      Muse Spark's ``temperature`` and ``eps``. Not bitwise with native: the
      gate's gradient sums over tokens in another order.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.muse_spark_residual import (
    REGION as _INDUCTOR_TRITON_REGION,
)

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B": {"D": 8192},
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
        is_deterministic=True, is_bitwise=False, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_muse_spark_residual(
    stream_TD: torch.Tensor,
    branch_TD: torch.Tensor,
    gate_D: torch.Tensor,
    *,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    scaled_gate_1D = gate_D.reshape(1, -1).float() / temperature
    beta_1D = torch.sigmoid(scaled_gate_1D)
    alpha_squared_1D = torch.sigmoid(-scaled_gate_1D) * (1.0 + beta_1D)
    alpha_1D = torch.sqrt(torch.clamp(alpha_squared_1D, min=eps))
    output_TD = alpha_1D * stream_TD + beta_1D * branch_TD.to(stream_TD.dtype)
    return output_TD.to(stream_TD.dtype)


def muse_spark_residual(
    stream_TD: torch.Tensor,
    branch_TD: torch.Tensor,
    gate_D: torch.Tensor,
    *,
    temperature: float,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Add a branch to the residual stream with gated, norm-preserving weights.

    Args:
        stream_TD: The residual stream, ``[T, D]``.
        branch_TD: The attention or feed-forward branch, ``[T, D]``.
        gate_D: The gate per model dim, ``[D]``.
        temperature: The gate's divisor.
        eps: The lower bound of ``alpha ** 2``.
        backend: ``"native"`` or ``"inductor_triton"`` (``temperature=0.3``,
            ``eps=1e-3`` only).

    Returns:
        ``alpha_1D * stream_TD + beta_1D * branch_TD`` in ``stream_TD``'s
        dtype, ``[T, D]``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs or scalars it doesn't
            support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_muse_spark_residual(
            stream_TD, branch_TD, gate_D, temperature=temperature, eps=eps
        )
    _NUMERICS[backend].check()
    (output_TD,) = _INDUCTOR_TRITON_REGION(
        stream_TD, branch_TD, gate_D, temperature=temperature, eps=eps
    )
    return output_TD
