# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PLE convolution: ``gated_TC + silu(causal_depthwise_conv(normed_TC))``.

Copies torchtitan's ``ple_conv`` local_compile region in Qwen3.8 Flash Next
(``qwen3_8_flash_next.embedding.PLELayer._conv``), which Qwen4 reuses: the
per-layer embedding (PLE) update, a causal depthwise convolution over the
normalized gated values, dilated, reset at document boundaries::

    shift_w = (W - 1 - w) * dilation
    conv_TC[t] = sum_w normed_TC[t - shift_w] * weight_C1W[:, 0, w]
                 (in fp32; a tap before t's document start is zero)
    out_TC = gated_TC + silu(conv_TC cast to gated's dtype)

A token's document starts at the last ``document_positions_T == 0`` at or
before it (index 0 if none: the document continues from the previous
microbatch).

Dims: T tokens (dynamic), C channels (residual streams times model dim),
W kernel width. ``MODEL_DIMS`` lists the fixed dims of each model that runs
the op; ``dilation`` is the n-gram size, 3 in every model.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/ple_conv``) that
      sum the weight's gradient over tokens in the order of ATen's column
      reduction and round everything else where native's kernels do.
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take (not contiguous bf16, C not a multiple of 4,
      more than 8 taps, a reach past 64 tokens) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.ple_conv import ple_conv as _triton_ple_conv
from torchtitan_kernels.kernels.triton.ple_conv.kernels import covers as _triton_covers

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B-text": {"C": 10240, "W": 4},
    "Qwen4 35B-A3B": {"C": 8192, "W": 4},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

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
# keeps it equal to the op's record, verification/records/ple_conv.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _tail_kernel (backward at Qwen3.8
    # Flash Next 125B-A6B-text @ 129 tokens): ptxv's simulation doesn't reproduce the
    # GPU's output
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


def native_ple_conv(
    gated_TC: torch.Tensor,
    normed_TC: torch.Tensor,
    document_positions_T: torch.Tensor,
    conv_weight_C1W: torch.Tensor,
    *,
    dilation: int,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    indices_T = torch.arange(gated_TC.shape[0], device=gated_TC.device)
    # torchtitan's document_starts.
    position_indices_T = torch.arange(
        document_positions_T.numel(), device=document_positions_T.device
    )
    starts_T = (
        torch.where(document_positions_T == 0, position_indices_T, 0).cummax(0).values
    )
    kernel_size = conv_weight_C1W.shape[-1]
    taps_TC = []
    for tap in range(kernel_size):
        source_T = indices_T - (kernel_size - 1 - tap) * dilation
        taps_TC.append(
            normed_TC[source_T.clamp_min(0)].float()
            * (source_T >= starts_T).unsqueeze(-1)
        )
    conv_TC = torch.zeros_like(gated_TC, dtype=torch.float32)
    # Cross-correlation's last coefficient multiplies the current token.
    for tap, shifted_TC in enumerate(taps_TC):
        conv_TC = conv_TC + shifted_TC * conv_weight_C1W[:, 0, tap].float()
    return gated_TC + torch.nn.functional.silu(conv_TC.to(gated_TC.dtype))


def ple_conv(
    gated_TC: torch.Tensor,
    normed_TC: torch.Tensor,
    document_positions_T: torch.Tensor,
    conv_weight_C1W: torch.Tensor,
    *,
    dilation: int,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Add the dilated causal convolution of the normalized gated values.

    Args:
        gated_TC: The gated lexical values, ``[T, C]``.
        normed_TC: Their grouped RMSNorm, ``[T, C]``.
        document_positions_T: Each token's position in its document, ``[T]``,
            int64; no gradient.
        conv_weight_C1W: The depthwise convolution's weight, ``[C, 1, W]``.
        dilation: The distance between taps, in tokens.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``gated_TC + silu(conv_TC)``, ``[T, C]`` in gated's dtype, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    args = (gated_TC, normed_TC, document_positions_T, conv_weight_C1W)
    if backend == Backend.NATIVE.value:
        return native_ple_conv(*args, dilation=dilation)
    _NUMERICS[backend].check()
    if not _triton_covers(*args, dilation):
        # Inputs the kernels don't take (no model's): native, which is
        # bitwise with itself.
        return native_ple_conv(*args, dilation=dilation)
    return _triton_ple_conv(*args, dilation=dilation)
