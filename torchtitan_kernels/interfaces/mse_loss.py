# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MSE loss: ``sum((pred_BLC.float() - labels_BLC.float()) ** 2)``.

Copies torchtitan's ``loss`` local_compile region
(``torchtitan.components.loss.mse_loss``): the squared error of the fp32-upcast
prediction against the detached target, summed over every element. Flux's
``MSELoss`` runs it on the predicted flow-matching velocity of the packed image
latents; the target takes no gradient.

Dims: B images (dynamic), L latent patches per image (dynamic: ``(img_size //
16) ** 2``, 256 for the 256-pixel images of the Flux recipes), C channels per
patch (16 latent channels x a 2 x 2 patch). ``MODEL_DIMS`` lists the fixed dims
of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/mse_loss``). Its loss sums in
      Inductor's order, not eager's, so it isn't bitwise with native; its
      gradient is.
    - TRITON: hand-written Triton kernels (``kernels/triton/mse_loss``) that
      sum the squared errors in the order of ATen's full reduction. Bitwise
      with native on GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and
      Triton 3.9.0; other builds or GPUs can change native's order. Nothing
      checks the target at run time. Inputs the kernels don't take (fewer
      than 2048 elements, other dtypes or layouts) run native. Default: as
      fast as INDUCTOR_TRITON at every model case (within 2%), 1.27x faster
      at 256k tokens (where INDUCTOR_TRITON's index arithmetic over a
      symbolic image count is slower than ``torch.compile``'s), and bitwise.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.mse_loss import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.mse_loss import (
    covers as _triton_covers,
    mse_loss as _triton_mse_loss,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Flux flux-dev": {"C": 64},
    "Flux flux-schnell": {"C": 64},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # The loss sums over images and patches, so it is not batch invariant.
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=False, is_batch_invariant=False
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/mse_loss.json.
_SAFETY: dict[str, Safety] = {
    Backend.INDUCTOR_TRITON.value: Safety(
        memory_safe=True,
        race_free=True,
        terminates=True,
        initialized=True,
        schedule_deterministic=True,
    ),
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


def native_mse_loss(pred_BLC: torch.Tensor, labels_BLC: torch.Tensor) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    return torch.nn.functional.mse_loss(
        pred_BLC.float(), labels_BLC.float().detach(), reduction="sum"
    )


def mse_loss(
    pred_BLC: torch.Tensor,
    labels_BLC: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Summed squared error of the fp32-upcast prediction and target.

    Args:
        pred_BLC: The prediction, ``[B, L, C]`` bf16.
        labels_BLC: The target, ``[B, L, C]`` bf16; it takes no gradient.
        backend: ``"triton"`` (default), ``"native"`` or ``"inductor_triton"``.

    Returns:
        The summed squared error, a fp32 scalar, forward and backward, with the
        numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_mse_loss(pred_BLC, labels_BLC)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        if not _triton_covers(pred_BLC, labels_BLC):
            # Inputs the kernels don't take (no model's at 32 tokens or more):
            # native, which is bitwise with itself.
            return native_mse_loss(pred_BLC, labels_BLC)
        return _triton_mse_loss(pred_BLC, labels_BLC)
    (loss,) = _INDUCTOR_TRITON_REGION(pred_BLC, labels_BLC)
    return loss
