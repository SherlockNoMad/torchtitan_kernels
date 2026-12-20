# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 short convolution: a residual depthwise causal convolution.

Implements torchtitan's ``inkling2_short_convolution`` kernel override
(``inkling2.attention._local_short_convolution``, which ``short_convolution``
calls on each rank's packed documents)::

    --override inkling2_short_convolution:torchtitan_kernels.interfaces.inkling2_short_convolution.inkling2_short_convolution

With ``xf = x_TD.float()`` and ``wf = weight_DCK[:, 0].float()``::

    win[t, d, k] = xf[t - K + 1 + k, d], or 0 where K - 1 - k > positions_T[t]
                   (a tap before the token's document) or t - K + 1 + k < 0
    out[t, d] = (sum_k win[t, d, k] * wf[d, k] + xf[t, d]) / sqrt(K + 1)

in fp32, rounded once to ``x_TD``'s dtype. Eager CUDA sums the K = 4 products
as ``(p0 + p2) + (p1 + p3)`` and multiplies by the fp32 reciprocal of
``sqrt(K + 1)``. Its backward rounds the residual's and the taps' parts of
``x_TD``'s gradient to ``x_TD``'s dtype separately, then adds them; the
weight's gradient sums over tokens.

Call sites, every layer of every flavor: the attention output and the MoE
output (D = model dim), and a sliding-window layer's key and value
projections (D = KV heads x head dim). ``x_TD`` is bf16 (FSDP mixed
precision), the weight an fp32 parameter that keeps its dtype, the positions
int64. Inkling 2 bans tensor and context parallelism, and expert
parallelism doesn't shard these tensors.

Dims: T tokens (dynamic), D channels, K taps. ``MODEL_DIMS`` lists the fixed
dims of each model that runs the op, one entry per distinct D.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/inkling2_short_convolution``) that sum the weight's
      gradient over tokens in the order of ATen's column reduction and round
      everything else where native's kernels do. Bitwise with native on
      GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Default. Takes contiguous bf16 ``x_TD``, fp32
      ``weight_DCK`` with K = 4 and int64 ``positions_T`` (every Inkling 2
      flavor's); raises ``ValueError`` for other inputs.
"""

import enum
import math

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.inkling2_short_convolution import (
    inkling2_short_convolution as _triton_inkling2_short_convolution,
)
from torchtitan_kernels.kernels.triton.inkling2_short_convolution.kernels import (
    covers as _triton_covers,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#9,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor, unsharded (Inkling 2 bans TP and CP).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Inkling 2 2-small residual stream": {"D": 4608, "K": 4},
    "Inkling 2 2-small keys and values": {"D": 1024, "K": 4},
    "Inkling 2 2-mini residual stream": {"D": 2304, "K": 4},
    "Inkling 2 2-mini keys and values": {"D": 1024, "K": 4},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

# A token reads earlier tokens of its document only: the documents are the
# sequences.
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
# keeps it equal to the op's record,
# verification/records/inkling2_short_convolution.json.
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


def native_inkling2_short_convolution(
    x_TD: torch.Tensor, weight_DCK: torch.Tensor, positions_T: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's
    ``_local_short_convolution``."""
    kernel_size = weight_DCK.size(-1)
    windows_TDK = torch.nn.functional.pad(
        x_TD.float(), (0, 0, kernel_size - 1, 0)
    ).unfold(0, kernel_size, 1)
    lags_K = torch.arange(kernel_size - 1, -1, -1, device=x_TD.device)
    windows_TDK = windows_TDK.masked_fill(lags_K > positions_T[:, None, None], 0)
    conv_TD = (windows_TDK * weight_DCK[:, 0, :].float()).sum(-1)
    return ((conv_TD + x_TD.float()) / math.sqrt(kernel_size + 1)).to(x_TD.dtype)


def inkling2_short_convolution(
    x_TD: torch.Tensor,
    weight_DCK: torch.Tensor,
    positions_T: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Residual depthwise causal convolution of one rank's packed documents.

    Args:
        x_TD: The packed tokens, ``[T, D]``; its dtype is the output's.
        weight_DCK: The depthwise taps, ``[D, 1, K]``, oldest first.
        positions_T: Each token's position in its document, ``[T]``,
            integer; no gradient.
        backend: ``"triton"`` or ``"native"``.

    Returns:
        ``(conv(x_TD) + x_TD) / sqrt(K + 1)``, ``[T, D]``, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_inkling2_short_convolution(x_TD, weight_DCK, positions_T)
    _NUMERICS[backend].check()
    if not _triton_covers(x_TD, weight_DCK, positions_T):
        raise ValueError(
            "The triton backend of inkling2_short_convolution takes contiguous "
            "CUDA tensors: bf16 x_TD [T, D], fp32 weight_DCK [D, 1, 4] and "
            f"int64 positions_T [T]; got x_TD {_describe(x_TD)}, weight_DCK "
            f"{_describe(weight_DCK)}, positions_T {_describe(positions_T)}."
        )
    return _triton_inkling2_short_convolution(x_TD, weight_DCK, positions_T)


def _describe(t: torch.Tensor) -> str:
    layout = "contiguous" if t.is_contiguous() else f"strides {t.stride()}"
    return f"{t.dtype} {list(t.shape)} {layout} on {t.device}"
