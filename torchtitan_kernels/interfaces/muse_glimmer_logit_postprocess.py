# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer logit postprocess: ``temp * tanh(fp32(logits_TV) * multiplier / temp)``.

Copies torchtitan's ``muse_glimmer_logit_postprocess`` local_compile region
(``torchtitan.models.muse_glimmer.model.SoftCappedLinear.postprocess_logits``):
the LM head's bf16 logits upcast to fp32, scaled by the output multiplier and
soft-capped with tanh; without a soft cap, only scaled. Muse Glimmer 30B uses
``output_multiplier = 0.19611613513``, ``output_soft_cap_temp = 20.0``.

Dims: T tokens (dynamic), V vocab. ``MODEL_DIMS`` lists the fixed dims of each
model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Muse Glimmer 30B": {"V": 202048},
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


def native_muse_glimmer_logit_postprocess(
    logits_TV: torch.Tensor,
    *,
    output_multiplier: float,
    output_soft_cap_temp: float | None,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    logits_TV = logits_TV.float()
    if output_soft_cap_temp is not None:
        logits_TV = output_soft_cap_temp * torch.tanh(
            logits_TV * output_multiplier / output_soft_cap_temp
        )
    else:
        logits_TV = logits_TV * output_multiplier
    return logits_TV


def muse_glimmer_logit_postprocess(
    logits_TV: torch.Tensor,
    *,
    output_multiplier: float,
    output_soft_cap_temp: float | None,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Scale and soft-cap Muse Glimmer's logits, in fp32.

    Args:
        logits_TV: The LM head's logits, ``[T, V]``.
        output_multiplier: The logits' scale.
        output_soft_cap_temp: The tanh soft cap, or None for no cap.
        backend: ``"native"``.

    Returns:
        ``temp * tanh(fp32(logits_TV) * output_multiplier / temp)`` (or
        ``fp32(logits_TV) * output_multiplier`` without a cap), fp32,
        ``[T, V]``, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    return native_muse_glimmer_logit_postprocess(
        logits_TV,
        output_multiplier=output_multiplier,
        output_soft_cap_temp=output_soft_cap_temp,
    )
