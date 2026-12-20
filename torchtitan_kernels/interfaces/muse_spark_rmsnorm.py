# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark RMSNorm: ``rms_norm(x_TD, (weight_D + gain_center).to(x.dtype))``.

Copies torchtitan's ``muse_spark_rmsnorm`` local_compile region
(``muse_spark.model.MuseSparkRMSNorm.forward``): ``F.rms_norm`` over the last
dim, in ``x``'s dtype, with the gain-centered weight ``weight + gain_center``
cast to that dtype (so the fused kernel runs), or without a weight for the
norms that have none.

Dims: T tokens (dynamic), D the normalized dim. ``MODEL_DIMS`` lists the fixed
dims of each use in each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels (``kernels/triton/muse_spark_rmsnorm``)
      that add in the order of native's RMSNorm, torch's fused CuTe-DSL kernel
      (``torch._native``), weight gradient included. Bitwise with native on
      GB300 (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
      4.8.1 and Triton 3.9.0; other builds or GPUs can change native's order.
      Nothing checks the target at run time. Raises for inputs the kernels
      don't take.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.muse_spark_rmsnorm import (
    muse_spark_rmsnorm as _triton_muse_spark_rmsnorm,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor and use, unsharded (TP 1). attention_norm and
# ffn_norm read the fp32 residual stream; the others take bf16 inputs.
# tok_embeddings.norm and post_attention_norm have no weight. The multimodal
# flavor adds perception_emb_norm, with tok_embeddings.norm's dims.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B tok_embeddings.norm": {"D": 8192},
    "Muse Spark 816B-A42B attention_norm/ffn_norm": {"D": 8192},
    "Muse Spark 816B-A42B post_attention_norm": {"D": 8192},
    "Muse Spark 816B-A42B pre_expert_norm": {"D": 4096},
    "Muse Spark 816B-A42B norm": {"D": 8192},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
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
# keeps it equal to the op's record, verification/records/muse_spark_rmsnorm.json.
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


def native_muse_spark_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor | None,
    *,
    gain_center: float,
    eps: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    input_dtype = x_TD.dtype
    effective_weight_D = None
    if weight_D is not None:
        effective_weight_D = (weight_D + gain_center).to(input_dtype)
    output_TD = torch.nn.functional.rms_norm(
        x_TD, (x_TD.shape[-1],), effective_weight_D, eps
    )
    return output_TD.to(input_dtype)


def muse_spark_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor | None,
    *,
    gain_center: float,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """RMSNorm over the last dim with the gain-centered weight.

    Args:
        x_TD: The input, ``[T, D]``.
        weight_D: The weight, ``[D]``, stored minus ``gain_center``; None for a
            norm without one.
        gain_center: Added to the weight; unused without a weight.
        eps: The RMSNorm epsilon.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``rms_norm(x_TD, (weight_D + gain_center).to(x_TD.dtype))``, ``[T, D]``
        in ``x_TD``'s dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_muse_spark_rmsnorm(
            x_TD, weight_D, gain_center=gain_center, eps=eps
        )
    _NUMERICS[backend].check()
    return _triton_muse_spark_rmsnorm(x_TD, weight_D, gain_center=gain_center, eps=eps)
