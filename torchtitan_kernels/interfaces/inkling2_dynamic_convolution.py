# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inkling 2 dynamic convolution: a residual causal convolution with static
per-channel taps plus per-token, per-KV-head taps.

Implements torchtitan's ``inkling2_dynamic_convolution`` kernel override
(``inkling2.attention._local_dynamic_convolution``, which
``_dynamic_convolution`` calls on each rank's packed documents)::

    --override inkling2_dynamic_convolution:torchtitan_kernels.interfaces.inkling2_dynamic_convolution.inkling2_dynamic_convolution

Taps are in lag order (l = 0 is the current token). With ``xf =
x_TD.float()`` and D = J * N::

    w[t, d, l] = static_KD[l, d].float() + taps_TJK[t, d // N, l].float()
    win[t, d, l] = xf[t - l, d], or 0 where l > positions_T[t] (a tap before
                   the token's document) or t - l < 0
    out[t, d] = (sum_l win[t, d, l] * w[t, d, l] + xf[t, d]) / sqrt(2 K + 1)

in fp32, rounded once to ``x_TD``'s dtype. Eager CUDA sums the K = 4 products
as ``(p0 + p2) + (p1 + p3)`` (by lag) and multiplies by the fp32 reciprocal
of ``sqrt(2 K + 1)``. Its backward rounds the residual's and the taps' parts
of ``x_TD``'s gradient to ``x_TD``'s dtype separately, then adds them;
``static_KD``'s gradient sums over tokens, ``taps_TJK``'s over each head's
channels.

Call sites: a full-attention layer's key and value projections. ``x_TD`` and
``taps_TJK`` are bf16 linear outputs; ``static_KD`` is a parameter, bf16
under FSDP mixed precision and fp32 under autocast (single device or DDP);
the positions are int64. Inkling 2 bans tensor and context parallelism, and
expert parallelism doesn't shard these tensors.

Dims: T tokens (dynamic), D = J * N channels, J KV heads, K taps.
``MODEL_DIMS`` lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/inkling2_dynamic_convolution``) that sum
      ``static_KD``'s gradient over tokens and ``taps_TJK``'s over each head's
      channels in the orders of ATen's reductions and round everything else
      where native's kernels do. Bitwise with native on GB300 (sm_103) with
      torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs
      can change native's order. Nothing checks the target at run time.
      Default. Takes contiguous bf16 ``x_TD`` and ``taps_TJK`` with K = 4 and
      a power-of-two head width N <= 128, bf16 or fp32 ``static_KD`` and
      int64 ``positions_T`` (every Inkling 2 flavor's); raises ``ValueError``
      for other inputs.
"""

import enum
import math

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.inkling2_dynamic_convolution import (
    inkling2_dynamic_convolution as _triton_inkling2_dynamic_convolution,
)
from torchtitan_kernels.kernels.triton.inkling2_dynamic_convolution.kernels import (
    covers as _triton_covers,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#24,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor, unsharded (Inkling 2 bans TP and CP).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Inkling 2 2-small": {"D": 1024, "J": 8, "K": 4},
    "Inkling 2 2-mini": {"D": 1024, "J": 8, "K": 4},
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
# verification/records/inkling2_dynamic_convolution.json.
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


def native_inkling2_dynamic_convolution(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's
    ``_local_dynamic_convolution``."""
    _, num_heads, kernel_size = taps_TJK.shape
    windows_TDK = torch.nn.functional.pad(
        x_TD.float(), (0, 0, kernel_size - 1, 0)
    ).unfold(0, kernel_size, 1)
    lags_K = torch.arange(kernel_size - 1, -1, -1, device=x_TD.device)
    windows_TDK = windows_TDK.masked_fill(lags_K > positions_T[:, None, None], 0)
    # Dynamic taps use lag order (current token first), unlike conv1d weights.
    windows_TJNK = windows_TDK.flip(-1).unflatten(1, (num_heads, -1))
    weights_TJNK = static_KD.float().T.unflatten(
        0, (num_heads, -1)
    ) + taps_TJK.float().unsqueeze(2)
    conv_TD = (windows_TJNK * weights_TJNK).sum(-1).flatten(1)
    return ((conv_TD + x_TD.float()) / math.sqrt(2 * kernel_size + 1)).to(x_TD.dtype)


def inkling2_dynamic_convolution(
    x_TD: torch.Tensor,
    static_KD: torch.Tensor,
    taps_TJK: torch.Tensor,
    positions_T: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Residual causal convolution with static plus per-token taps, on one rank.

    Args:
        x_TD: The packed tokens, ``[T, D]``, D = J * N; its dtype is the
            output's.
        static_KD: The per-channel taps, ``[K, D]``, in lag order.
        taps_TJK: The per-token, per-KV-head taps, ``[T, J, K]``, in lag
            order.
        positions_T: Each token's position in its document, ``[T]``,
            integer; no gradient.
        backend: ``"triton"`` or ``"native"``.

    Returns:
        ``(conv(x_TD) + x_TD) / sqrt(2 K + 1)``, ``[T, D]``, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    args = (x_TD, static_KD, taps_TJK, positions_T)
    if backend == Backend.NATIVE.value:
        return native_inkling2_dynamic_convolution(*args)
    _NUMERICS[backend].check()
    if not _triton_covers(*args):
        raise ValueError(
            "The triton backend of inkling2_dynamic_convolution takes contiguous "
            "CUDA tensors: bf16 x_TD [T, D], bf16 or fp32 static_KD [4, D], bf16 "
            "taps_TJK [T, J, 4] with D / J a power of two from 4 to 128, and "
            "int64 positions_T [T]; got "
            + ", ".join(
                f"{name} {_describe(t)}"
                for name, t in zip(
                    ("x_TD", "static_KD", "taps_TJK", "positions_T"), args
                )
            )
            + "."
        )
    return _triton_inkling2_dynamic_convolution(*args)


def _describe(t: torch.Tensor) -> str:
    layout = "contiguous" if t.is_contiguous() else f"strides {t.stride()}"
    return f"{t.dtype} {list(t.shape)} {layout} on {t.device}"
