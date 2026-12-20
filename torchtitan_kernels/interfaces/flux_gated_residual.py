# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flux gated residual: ``x + gate * y``, a branch output added to the
residual stream, scaled by its adaLN gate.

Implements torchtitan's ``flux_gated_residual`` kernel override
(``flux.layers._gated_residual``)::

    --override flux_gated_residual:torchtitan_kernels.interfaces.flux_gated_residual.flux_gated_residual

Eager rounds the product ``gate * y`` to the input dtype, then the sum. Its
backward passes the output gradient ``g`` on as ``x``'s gradient, returns
``bf16(gate * g)`` as ``y``'s, and sums the products ``bf16(g * y)`` over L
for ``gate``'s (the mul's ``sum_to_size``: ATen's reduction over dim 1, fp32
accumulators, rounded once), in the order of its sum over dim 0 of an
``[L, B * D]``.

Call sites, every block of every flavor: each double block's image and text
streams, twice each (after attention and after the MLP), and each single
block's joint stream. ``x_BLD`` (the residual stream) and ``y_BLD`` (a
linear layer's output) are contiguous; ``gate_B1D`` is a chunk of a
modulation output ``[B, chunks * D]`` viewed as ``[B, 1, D]``. All are bf16
(FSDP mixed precision). The output gradient can be a slice along L: at the
last double block, whose outputs the single blocks' joint stream
concatenates, it is a slice of the concat's gradient. Flux has no tensor
parallelism; context parallelism shards L.

Dims: B images (dynamic), L tokens per image, D hidden size. ``MODEL_DIMS``
lists each call site's fixed dims: L, D and the modulation chunks of
``gate_B1D``. The Flux recipes train on 256-pixel images (256 image tokens)
with 512 text tokens (flux-dev) or 256 (flux-schnell, flux-debug).

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/flux_gated_residual``): one pass forward, one pass
      backward that writes ``y``'s gradient and adds the gate's sums in ATen's
      order. Bitwise with native on GB300 (sm_103, 152 SMs) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change ATen's order. Nothing checks the target at run time. Inputs the
      kernels don't take raise ``ValueError``. Default: a kernel override
      calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.flux_gated_residual import (
    flux_gated_residual as _triton_flux_gated_residual,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#29,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per call site, per rank (FSDP only, except the flux-debug
# integration test's context parallelism 2, which halves L).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Flux flux-dev double block image": {"D": 3072, "L": 256, "chunks": 6},
    "Flux flux-dev double block text": {"D": 3072, "L": 512, "chunks": 6},
    "Flux flux-dev single block": {"D": 3072, "L": 768, "chunks": 3},
    "Flux flux-schnell double block image": {"D": 3072, "L": 256, "chunks": 6},
    "Flux flux-schnell double block text": {"D": 3072, "L": 256, "chunks": 6},
    "Flux flux-schnell single block": {"D": 3072, "L": 512, "chunks": 3},
    "Flux flux-debug double block image": {"D": 1536, "L": 256, "chunks": 6},
    "Flux flux-debug double block text": {"D": 1536, "L": 256, "chunks": 6},
    "Flux flux-debug single block": {"D": 1536, "L": 512, "chunks": 3},
    "Flux flux-debug CP2 double block image": {"D": 1536, "L": 128, "chunks": 6},
    "Flux flux-debug CP2 double block text": {"D": 1536, "L": 128, "chunks": 6},
    "Flux flux-debug CP2 single block": {"D": 1536, "L": 256, "chunks": 3},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

# The output and the input gradients are elementwise. The gate's gradient
# sums over L in an order fixed by L below 1021 tokens per image (every Flux
# call site); from there ATen can split the sums across CTAs, by a count that
# depends on B.
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Bitwise on the target above, so batch invariant as native is.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/flux_gated_residual.json.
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


def native_flux_gated_residual(
    x_BLD: torch.Tensor, y_BLD: torch.Tensor, *, gate_B1D: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's
    ``_gated_residual``."""
    return x_BLD + gate_B1D * y_BLD


def flux_gated_residual(
    x_BLD: torch.Tensor,
    y_BLD: torch.Tensor,
    *,
    gate_B1D: torch.Tensor,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Add Flux's branch output ``y_BLD``, scaled by its gate, to the
    residual stream ``x_BLD``.

    Args:
        x_BLD: The residual stream, ``[B, L, D]``.
        y_BLD: The branch output, ``[B, L, D]``.
        gate_B1D: The branch's adaLN gate, ``[B, 1, D]``.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``x_BLD + gate_B1D * y_BLD``, ``[B, L, D]``, forward and backward,
        with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_flux_gated_residual(x_BLD, y_BLD, gate_B1D=gate_B1D)
    _NUMERICS[backend].check()
    return _triton_flux_gated_residual(x_BLD, y_BLD, gate_B1D=gate_B1D)
