# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark input-scaled RMSNorm: ``rms_norm((weight_D + gain_center) * x_TD)``.

Copies torchtitan's ``muse_spark_input_scaled_rmsnorm`` local_compile region
(``muse_spark.model.MuseSparkRMSNormWithInputScale.forward``): the input is
scaled by the gain-centered weight ``weight + gain_center`` first, then
RMS-normalized over the last dim without a weight (``F.rms_norm``), and cast
back to ``x``'s dtype.

Dims: T rows (dynamic): tokens, or routed token copies for
``routed_experts.output_postprocess``; D the normalized dim. ``MODEL_DIMS``
lists the fixed dims of each use in each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/muse_spark_input_scaled_rmsnorm``),
      for each use's D and Muse Spark's ``gain_center`` and ``eps``.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/muse_spark_input_scaled_rmsnorm``) that add in the
      order of native's RMSNorm, torch's fused CuTe-DSL kernel
      (``torch._native``). Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132, nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0;
      other builds or GPUs can change native's order (on H100, D = 8192
      differs). Nothing checks the target at run time. Inputs the kernels
      don't take run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.muse_spark_input_scaled_rmsnorm import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.muse_spark_input_scaled_rmsnorm import (
    covers as _triton_covers,
    muse_spark_input_scaled_rmsnorm as _triton_muse_spark_input_scaled_rmsnorm,
)

# Fixed dims per model flavor and use, unsharded (TP 1). The multimodal flavor
# shares the text flavor's dims.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B post_ffn_norm": {"D": 8192},
    "Muse Spark 816B-A42B routed_experts.output_postprocess": {"D": 4096},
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
        is_deterministic=True, is_bitwise=False, is_batch_invariant=True
    ),
    # Bitwise on the target above.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_muse_spark_input_scaled_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    gain_center: float,
    eps: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    input_dtype = x_TD.dtype
    scaled_TD = (weight_D + gain_center) * x_TD
    output_TD = torch.nn.functional.rms_norm(
        scaled_TD, (scaled_TD.shape[-1],), None, eps
    )
    return output_TD.to(input_dtype)


def muse_spark_input_scaled_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    gain_center: float,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Scale the input by the gain-centered weight, then RMSNorm the last dim.

    Args:
        x_TD: The input, ``[T, D]``.
        weight_D: The weight, ``[D]``, stored minus ``gain_center``.
        gain_center: Added to the weight.
        eps: The RMSNorm epsilon.
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        ``rms_norm((weight_D + gain_center) * x_TD)``, ``[T, D]`` in ``x_TD``'s
        dtype, forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_muse_spark_input_scaled_rmsnorm(
            x_TD, weight_D, gain_center=gain_center, eps=eps
        )
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        if not _triton_covers(x_TD, weight_D):
            # Inputs the kernels don't take: native, which is bitwise with
            # itself.
            return native_muse_spark_input_scaled_rmsnorm(
                x_TD, weight_D, gain_center=gain_center, eps=eps
            )
        return _triton_muse_spark_input_scaled_rmsnorm(
            x_TD, weight_D, gain_center=gain_center, eps=eps
        )
    (out_TD,) = _INDUCTOR_TRITON_REGION(
        x_TD, weight_D, gain_center=gain_center, eps=eps
    )
    return out_TD
