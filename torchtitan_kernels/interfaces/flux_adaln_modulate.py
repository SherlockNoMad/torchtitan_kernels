# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flux adaLN modulation: ``(1 + scale) * layer_norm(x) + shift``.

Implements torchtitan's ``flux_adaln_modulate`` kernel override
(``flux.layers._adaln_modulate``)::

    --override flux_adaln_modulate:torchtitan_kernels.interfaces.flux_adaln_modulate.flux_adaln_modulate

``layer_norm`` has no weight or bias and eps 1e-6. Eager rounds to the input
dtype after each step: ``n = layer_norm(x)`` (ATen's kernel: mean and biased
variance over D in fp32), ``a = 1 + scale``, ``m = a * n``, ``out = m + shift``.
Its backward sums ``g`` and ``g * n`` over L for ``shift`` and ``scale``
(fp32 accumulators, rounded once), and runs ATen's layer-norm backward on
``g * a`` for ``x``.

Call sites, every block of every flavor: each double block's image and text
streams (twice each: before attention and before the MLP), each single
block's joint stream, and the last layer's image tokens. ``x_BLD`` is
contiguous except in the last layer, where it is the image part of the joint
stream (a slice along L); ``scale_B1D`` and ``shift_B1D`` are chunks of a
modulation output ``[B, chunks * D]`` viewed as ``[B, 1, D]``. All are bf16
(FSDP mixed precision). Flux has no tensor parallelism; context parallelism
shards L.

Dims: B images (dynamic), L tokens per image, D hidden size. ``MODEL_DIMS``
lists each call site's fixed dims: L, D, the modulation chunks of
``scale_B1D`` and ``shift_B1D``, and ``text_L``, the text tokens before the
image tokens in the last layer's joint stream (left out where ``x_BLD`` is
contiguous). The Flux recipes train on 256-pixel images (256 image tokens)
with 512 text tokens (flux-dev) or 256 (flux-schnell, flux-debug).

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/flux_adaln_modulate``) with ATen's LayerNorm order
      (``kernels/triton/layernorm_order.py``) and its sums over L in ATen's
      column order. Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Raises
      ``ValueError`` for inputs the kernels don't take (``kernels.covers``).
      Default: the kernel override calls this op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.flux_adaln_modulate import (
    flux_adaln_modulate as _triton_flux_adaln_modulate,
)

# eps of the parameter-free LayerNorm, as in torchtitan's _ADALN_NORM_EPS.
_EPS = 1e-6


# Its @kernel_override point is declared by SherlockNoMad/torchtitan#27,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per call site, per rank (FSDP only, except the flux-debug
# integration test's context parallelism 2, which halves L).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Flux flux-dev double block image": {"D": 3072, "L": 256, "chunks": 6},
    "Flux flux-dev double block text": {"D": 3072, "L": 512, "chunks": 6},
    "Flux flux-dev single block": {"D": 3072, "L": 768, "chunks": 3},
    "Flux flux-dev last layer": {"D": 3072, "L": 256, "chunks": 2, "text_L": 512},
    "Flux flux-schnell double block image": {"D": 3072, "L": 256, "chunks": 6},
    "Flux flux-schnell double block text": {"D": 3072, "L": 256, "chunks": 6},
    "Flux flux-schnell single block": {"D": 3072, "L": 512, "chunks": 3},
    "Flux flux-schnell last layer": {"D": 3072, "L": 256, "chunks": 2, "text_L": 256},
    "Flux flux-debug double block image": {"D": 1536, "L": 256, "chunks": 6},
    "Flux flux-debug double block text": {"D": 1536, "L": 256, "chunks": 6},
    "Flux flux-debug single block": {"D": 1536, "L": 512, "chunks": 3},
    "Flux flux-debug last layer": {"D": 1536, "L": 256, "chunks": 2, "text_L": 256},
    "Flux flux-debug CP2 double block image": {"D": 1536, "L": 128, "chunks": 6},
    "Flux flux-debug CP2 double block text": {"D": 1536, "L": 128, "chunks": 6},
    "Flux flux-debug CP2 single block": {"D": 1536, "L": 256, "chunks": 3},
    "Flux flux-debug CP2 last layer": {"D": 1536, "L": 128, "chunks": 2, "text_L": 128},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

# Each token's norm runs in an order fixed by D. The sums over L run in an
# order fixed by L below 1021 tokens per image (every Flux call site); from
# there ATen can split them across CTAs, by a count that depends on B.
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Bitwise on the target above, so batch invariant where native is.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/flux_adaln_modulate.json.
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


def native_flux_adaln_modulate(
    x_BLD: torch.Tensor, *, scale_B1D: torch.Tensor, shift_B1D: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's
    ``_adaln_modulate``."""
    norm_BLD = torch.nn.functional.layer_norm(x_BLD, (x_BLD.shape[-1],), eps=_EPS)
    return (1 + scale_B1D) * norm_BLD + shift_B1D


def flux_adaln_modulate(
    x_BLD: torch.Tensor,
    *,
    scale_B1D: torch.Tensor,
    shift_B1D: torch.Tensor,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """adaLN modulation of Flux's image and text tokens.

    Args:
        x_BLD: The tokens, ``[B, L, D]``; its dtype is the output's.
        scale_B1D: The modulation scale, ``[B, 1, D]``.
        shift_B1D: The modulation shift, ``[B, 1, D]``.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(1 + scale_B1D) * layer_norm(x_BLD) + shift_B1D``, ``[B, L, D]``,
        forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_flux_adaln_modulate(
            x_BLD, scale_B1D=scale_B1D, shift_B1D=shift_B1D
        )
    _NUMERICS[backend].check()
    return _triton_flux_adaln_modulate(x_BLD, scale_B1D=scale_B1D, shift_B1D=shift_B1D)
