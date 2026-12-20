# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 L2 clip: scale each head's row, then clip its L2 norm.

Implements torchtitan's ``inkling2_l2_clip`` kernel override
(``inkling2.attention._clip``, for Inkling 2 attention's queries, relative
states and keys)::

    --override inkling2_l2_clip:torchtitan_kernels.interfaces.inkling2_l2_clip.inkling2_l2_clip

With ``y = x.float() * scale.float()``, or ``y = x.float()`` without a
scale, over the last dim::

    out = y * min(1, threshold * reciprocal(norm(y) + 1e-6))

in fp32, rounded once to ``x``'s dtype. Eager CUDA computes the norm with
``torch.linalg.vector_norm`` (ATen's row reduction of ``acc + y * y``, then
``sqrt``) and ``threshold / t`` as ``reciprocal(t) * threshold``. Its
backward sums ``grad * y`` over each row for the clip factor's gradient,
passes it where the factor is below 1, and adds ``grad * factor`` and the
norm's gradient ``g_norm * (y / norm)`` (0 where the norm is 0); ``scale``'s
gradient sums ``grad_y * x.float()`` over T (ATen's column sum), cast to
``scale``'s dtype.

Call sites, every layer of both flavors: the queries ``[T, H, 128]`` with
``q_scale`` ``[H, 128]`` and threshold ``sqrt(512)``; the relative states
``[T, H, 16]`` with ``rel_scale`` ``[H, 16]`` and threshold 8; the keys
``[T, 8, 128]`` without a scale and threshold ``sqrt(512)``. ``x`` is a
contiguous projection, bf16 (or fp32 with fp32 compute). The scales are
parameters: bf16 under FSDP's mixed precision, fp32 when autocast casts
instead (one device or DDP). Inkling 2 bans tensor and context parallelism.

Dims: T tokens (dynamic), H heads, W row width. ``MODEL_DIMS`` lists the
fixed dims of each call site of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/inkling2_l2_clip``)
      that add each row's sums in the order of ATen's row reduction and the
      scale's gradient over tokens in the order of its column reduction, and
      round everything else where native's kernels do. Bitwise with native on
      GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Default, so a kernel override (which passes no
      ``backend``) runs it. Takes a contiguous bf16 or fp32 ``x`` with W =
      128 or a power of 2 from 4 to 32 (16-byte aligned if fp32 without a
      scale) and a contiguous bf16 or fp32 ``scale`` or None (every Inkling 2
      flavor's, debug ones included); raises ``ValueError`` for other
      inputs.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.inkling2_l2_clip import (
    inkling2_l2_clip as _triton_inkling2_l2_clip,
)
from torchtitan_kernels.kernels.triton.inkling2_l2_clip.kernels import (
    covers as _triton_covers,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#11,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor and call site, unsharded (Inkling 2 bans TP and
# CP; EP doesn't shard attention).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Inkling 2 2-small queries": {"H": 48, "W": 128},
    "Inkling 2 2-small relative states": {"H": 48, "W": 16},
    "Inkling 2 2-small keys": {"H": 8, "W": 128},
    "Inkling 2 2-mini queries": {"H": 24, "W": 128},
    "Inkling 2 2-mini relative states": {"H": 24, "W": 16},
    "Inkling 2 2-mini keys": {"H": 8, "W": 128},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

# ATen's row reduction gives each row of 128 or 16 the same lanes at any row
# count, so a token's rows don't depend on the batch; the scale's gradient sums
# over tokens.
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
# keeps it equal to the op's record, verification/records/inkling2_l2_clip.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _backward_columns_kernel (backward
    # at Inkling 2 2-mini queries @ 1 tokens): ptxv can't check it: error: Error: sass
    # 0x0c80: bad f32 operand -R20 `FCHK P1, R2, -R20`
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


def native_inkling2_l2_clip(
    x: torch.Tensor, threshold: float, *, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's ``_clip``."""
    y = x.float() if scale is None else x.float() * scale.float()
    norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    return (y * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def inkling2_l2_clip(
    x: torch.Tensor,
    threshold: float,
    *,
    scale: torch.Tensor | None = None,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Scale ``x``, then clip the L2 norm over its last dim to ``threshold``.

    Args:
        x: The rows to clip, ``[T, H, W]``; its dtype is the output's.
        threshold: The largest L2 norm a row keeps.
        scale: Per-head scales, ``[H, W]``, or None.
        backend: ``"triton"`` or ``"native"``.

    Returns:
        ``y * min(1, threshold / (norm(y) + 1e-6))`` with ``y = x * scale``,
        ``[T, H, W]`` in ``x``'s dtype, forward and backward, with the
        numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_inkling2_l2_clip(x, threshold, scale=scale)
    _NUMERICS[backend].check()
    if not _triton_covers(x, scale):
        raise ValueError(
            "The triton backend of inkling2_l2_clip takes contiguous CUDA "
            "tensors: bf16 or fp32 x [T, H, W] with W = 128 or 4, 8, 16, 32 "
            "(16-byte aligned if fp32 without a scale), and scale None or "
            f"bf16 or fp32 [H, W]; got x {_describe(x)}, scale "
            f"{None if scale is None else _describe(scale)}."
        )
    return _triton_inkling2_l2_clip(x, threshold, scale)


def _describe(t: torch.Tensor) -> str:
    layout = "contiguous" if t.is_contiguous() else f"strides {t.stride()}"
    return f"{t.dtype} {list(t.shape)} {layout} on {t.device}"
