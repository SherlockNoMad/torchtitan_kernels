# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention output gate: ``(out * sigmoid(gate))`` flattened to ``[T, H * V]``.

Implements torchtitan's ``qwen3_5_attn_output_gate`` kernel override
(``Qwen35Attention._apply_output_gate``, which Qwen3.8 Flash Next's and
Qwen4-MoE's ``QSAAttention`` inherit)::

    --override qwen3_5_attn_output_gate:torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate

Dims: T tokens (dynamic), H heads, V head dim. ``MODEL_DIMS`` lists the fixed
dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/attn_output_gate``), with ATen's
      sigmoid backward (its product order) decomposed in the recipe, so
      bitwise with native. Default.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/attn_output_gate``) that round as native's bf16 ops
      do, with ATen's fp32 sigmoid bit for bit
      (``kernels/triton/exact_div.py``) and its sigmoid backward's product
      order (which shows in subnormal gate gradients). Bitwise with native on
      GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
      Inputs the kernels don't take (see ``kernels.covers``) run native.

Example:
    >>> out_TD = attn_output_gate(out_THV, gate_THV)
    >>> ref_TD = attn_output_gate(out_THV, gate_THV, backend="native")
    >>> assert torch.equal(out_TD, ref_TD)  # INDUCTOR_TRITON declares is_bitwise
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.attn_output_gate import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.attn_output_gate import (
    covers as _triton_covers,
    run as _triton_run,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, including observed TP cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 0.8B": {"H": 8, "V": 256},
    "Qwen3.5 2B": {"H": 8, "V": 256},
    "Qwen3.5 4B": {"H": 16, "V": 256},
    "Qwen3.5 9B": {"H": 16, "V": 256},
    "Qwen3.5 27B": {"H": 24, "V": 256},
    "Qwen3.5 35B-A3B": {"H": 16, "V": 256},
    "Qwen3.5 122B-A10B": {"H": 32, "V": 256},
    "Qwen3.5 397B-A17B": {"H": 32, "V": 256},
    "Qwen3.6 27B": {"H": 24, "V": 256},
    "Qwen3.6 27B (TP4)": {"H": 6, "V": 256},
    "Qwen3.6 35B-A3B": {"H": 16, "V": 256},
    "Qwen3.6 35B-A3B (TP2)": {"H": 8, "V": 256},
    "Qwen3.8 27B": {"H": 24, "V": 256},
    "Qwen3.8 27B (TP4)": {"H": 6, "V": 256},
    "Qwen3.8 2.4T-A95B": {"H": 64, "V": 256},
    "Qwen3.8 2.4T-A95B (TP4)": {"H": 16, "V": 256},
    "Qwen3.8 Flash Next 125B-A6B": {"H": 24, "V": 256},
    "Qwen4-MoE 35B-A3B": {"H": 16, "V": 256},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.INDUCTOR_TRITON.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_attn_output_gate(
    out_THV: torch.Tensor, gate_THV: torch.Tensor
) -> torch.Tensor:
    """Reference implementation, in eager PyTorch.

    The same ops as torchtitan's ``Qwen35Attention._apply_output_gate``, so
    the same bits.
    """
    return (out_THV * torch.sigmoid(gate_THV)).reshape(out_THV.shape[0], -1)


def attn_output_gate(
    out_THV: torch.Tensor,
    gate_THV: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Gate the attention output and flatten heads into the feature dim.

    Args:
        out_THV: The inner attention output, ``[T, H, V]``.
        gate_THV: The output gate, ``[T, H, V]``.
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        ``(out_THV * sigmoid(gate_THV))`` as ``[T, H * V]``, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_attn_output_gate(out_THV, gate_THV)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        if not _triton_covers(out_THV, gate_THV):
            # Inputs the kernels don't take: native, which is bitwise with
            # itself.
            return native_attn_output_gate(out_THV, gate_THV)
        return _triton_run(out_THV, gate_THV)
    (out_TD,) = _INDUCTOR_TRITON_REGION(out_THV, gate_THV)
    return out_TD
