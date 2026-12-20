# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LayerNorm: ``weight * (x - mean) * rsqrt(var + eps) + bias`` over the last dim.

Implements torchtitan's ``layer_norm`` kernel override
(``models.common.nn_modules._layer_norm``, which every ``LayerNorm`` module
calls)::

    --override layer_norm:torchtitan_kernels.interfaces.layer_norm.layer_norm

``F.layer_norm`` over D (``normalized_shape == (D,)``), with ``weight`` and
``bias`` ``[D]`` or both None. Eager CUDA runs ATen's LayerNorm: per row, the
fp32 mean and biased variance (Welford), ``rstd = rsqrt(var + eps)``, the
output rounded once to ``x``'s dtype. Its backward returns the gradient of
``x`` and the sums over all rows of ``grad_out * (x - mean) * rstd`` and
``grad_out`` for ``weight`` and ``bias``, fp32 accumulators rounded once.

Call sites (every ``LayerNorm`` module; torchtitan with
SherlockNoMad/torchtitan#33): the vision encoders' block and merger norms
(Qwen3.5 and the models that reuse its encoder, Kimi K2.7, Muse Spark), Kimi
K3.1's indexer key norm, and Flux's parameter-free adaLN norms. Vision norms
are replicated across tensor and context parallel ranks, and the key norm
sees TP-gathered tokens, so every rank normalizes full rows of D. ``x`` is
contiguous ``[T, D]`` except: Kimi K2.7's projector norm, ``[T / 4, 4, D]``;
Flux's ``[B, L, D]``, whose last layer passes the image slice of the joint
stream. Inputs and parameters are bf16 (FSDP mixed precision).

Dims: T rows (dynamic), D normalized dim. ``MODEL_DIMS`` lists each call
site's D, eps, whether it has a weight and bias (``affine``), and its layout:
``group`` rows per leading index of a 3-D ``x`` (``[T / group, group, D]``),
and ``text_L``, the text tokens before Flux's image slice in its joint
stream (both left out for a contiguous ``[T, D]``).

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/layer_norm``) with
      ATen's LayerNorm order (``kernels/triton/layernorm_order.py``) and its
      weight and bias gradients' order. Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other
      builds or GPUs can change native's order. Nothing checks the target at
      run time. Raises ``ValueError`` for inputs the kernels don't take
      (``kernels.covers``). Default: the kernel override calls this op
      without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.layer_norm import (
    layer_norm as _triton_layer_norm,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#33,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per call site, per rank (full D on every rank). Qwen3.6, the
# Qwen3.8 debug and 27B flavors, Qwen3.8-Flash-Next and Qwen4-MoE build Qwen3.5's
# vision encoder; Muse Glimmer builds Muse Spark's. Flux's norms are the ones
# SherlockNoMad/torchtitan#27 replaces with flux_adaln_modulate.
MODEL_DIMS: dict[str, dict[str, int | float]] = {
    "Qwen3.5 0.8B vision": {"D": 768, "eps": 1e-6, "affine": 1},
    "Qwen3.5 2B, 4B vision": {"D": 1024, "eps": 1e-6, "affine": 1},
    "Qwen3.5 9B and up vision (+ Qwen3.6, Qwen3.8, Qwen4-MoE)": {
        "D": 1152,
        "eps": 1e-6,
        "affine": 1,
    },
    "Qwen3.5 debug vision": {"D": 256, "eps": 1e-6, "affine": 1},
    "Qwen3.8-Flash-Next debug vision": {"D": 128, "eps": 1e-6, "affine": 1},
    "Kimi K2.7 vision": {"D": 1152, "eps": 1e-5, "affine": 1},
    "Kimi K2.7 vision projector": {"D": 1152, "eps": 1e-5, "affine": 1, "group": 4},
    "Kimi K2.7 debug vision": {"D": 256, "eps": 1e-5, "affine": 1},
    "Kimi K2.7 debug vision projector": {
        "D": 256,
        "eps": 1e-5,
        "affine": 1,
        "group": 4,
    },
    "Kimi K3.1 indexer key norm": {"D": 128, "eps": 1e-5, "affine": 1},
    "Kimi K3.1 debug indexer key norm": {"D": 64, "eps": 1e-5, "affine": 1},
    "Muse Spark vision": {"D": 1536, "eps": 1e-5, "affine": 1},
    "Muse Spark debug vision": {"D": 64, "eps": 1e-5, "affine": 1},
    "Flux flux-dev": {"D": 3072, "eps": 1e-6, "affine": 0, "group": 768},
    "Flux flux-dev last layer": {
        "D": 3072,
        "eps": 1e-6,
        "affine": 0,
        "group": 256,
        "text_L": 512,
    },
    "Flux flux-schnell": {"D": 3072, "eps": 1e-6, "affine": 0, "group": 512},
    "Flux flux-schnell last layer": {
        "D": 3072,
        "eps": 1e-6,
        "affine": 0,
        "group": 256,
        "text_L": 256,
    },
    "Flux flux-debug": {"D": 1536, "eps": 1e-6, "affine": 0, "group": 512},
    "Flux flux-debug last layer": {
        "D": 1536,
        "eps": 1e-6,
        "affine": 0,
        "group": 256,
        "text_L": 256,
    },
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

# Each row's norm runs in an order fixed by D. The weight and bias gradients
# sum over every row, so the claim doesn't cover them.
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/layer_norm.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _backward_kernel (backward at
    # Qwen3.5 2B, 4B vision @ 65537 tokens): ptxv can't check it: error: Error: sass
    # 0x1ad0: FFMA2 operand R98.F32x2.HI_LO.NP not modeled `FADD2 R98, R92.F32x2.HI_LO,
    # -R98.F32x2.HI_LO.NP`
    Backend.TRITON.value: Safety(
        memory_safe=False,
        race_free=False,
        terminates=False,
        initialized=False,
        schedule_deterministic=False,
    ),
}


def get_safety(backend: str) -> Safety | None:
    """What ``backend``'s kernels guarantee about how they execute, as ptxv
    checked them; None for native, which is PyTorch's own code."""
    return _SAFETY.get(backend)


def native_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    normalized_shape: tuple[int, ...],
    eps: float,
) -> torch.Tensor:
    """Reference implementation: the same op as torchtitan's ``_layer_norm``."""
    return torch.nn.functional.layer_norm(x, normalized_shape, weight, bias, eps)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    normalized_shape: tuple[int, ...],
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """LayerNorm over the last dim.

    Args:
        x: The rows, ``[..., D]``; its dtype is the output's.
        weight: The scale, ``[D]``, or None (then ``bias`` is None too).
        bias: The shift, ``[D]``, or None.
        normalized_shape: ``(D,)``.
        eps: Added to the variance before the reciprocal square root.
        backend: ``"triton"`` or ``"native"``.

    Returns:
        ``weight * (x - mean) * rsqrt(var + eps) + bias``, ``x``'s shape,
        forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_layer_norm(
            x, weight, bias, normalized_shape=normalized_shape, eps=eps
        )
    _NUMERICS[backend].check()
    return _triton_layer_norm(
        x, weight, bias, normalized_shape=normalized_shape, eps=eps
    )
