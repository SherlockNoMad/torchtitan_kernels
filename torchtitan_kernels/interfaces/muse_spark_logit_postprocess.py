# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark logit postprocess: ``temp * tanh(logits_TV * multiplier / temp)``.

Copies torchtitan's ``muse_spark_logit_postprocess`` local_compile region
(``torchtitan.models.muse_spark.model.MuseSparkLMHead.postprocess_logits``):
the LM head's logits, fp32 (a ``HiMidLoLinear``), scaled by the output
multiplier and soft-capped with tanh; without a soft cap, only scaled. Unlike
``muse_glimmer_logit_postprocess``, it computes in the logits' dtype. Muse
Spark 816B-A42B uses ``output_multiplier = 0.17677669529663687``,
``output_soft_cap_temp = 20.0``.

Dims: T tokens (dynamic), V vocab. ``MODEL_DIMS`` lists the fixed dims of each
model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics

# Fixed dims per model flavor, including observed TP cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Spark 816B-A42B": {"V": 202048},
    "Muse Spark 816B-A42B (TP4)": {"V": 50512},
    "Muse Spark 816B-A42B (TP8)": {"V": 25256},
}


class Backend(enum.Enum):
    NATIVE = "native"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_muse_spark_logit_postprocess(
    logits_TV: torch.Tensor,
    *,
    output_multiplier: float,
    output_soft_cap_temp: float | None,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    scaled_logits_TV = logits_TV * output_multiplier
    if output_soft_cap_temp is None:
        return scaled_logits_TV
    return output_soft_cap_temp * torch.tanh(scaled_logits_TV / output_soft_cap_temp)


def muse_spark_logit_postprocess(
    logits_TV: torch.Tensor,
    *,
    output_multiplier: float,
    output_soft_cap_temp: float | None,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Scale and soft-cap Muse Spark's logits.

    Args:
        logits_TV: The LM head's logits, ``[T, V]``.
        output_multiplier: The logits' scale.
        output_soft_cap_temp: The tanh soft cap, or None for no cap.
        backend: ``"native"``.

    Returns:
        ``temp * tanh(logits_TV * output_multiplier / temp)`` (or
        ``logits_TV * output_multiplier`` without a cap), ``[T, V]``, forward
        and backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    return native_muse_spark_logit_postprocess(
        logits_TV,
        output_multiplier=output_multiplier,
        output_soft_cap_temp=output_soft_cap_temp,
    )
