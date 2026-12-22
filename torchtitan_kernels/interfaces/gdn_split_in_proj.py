# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GDN in_proj split: ``(mixed_qkv_TQ, a_TH, b_TH, gate_THV)`` from ``projected_TC``.

Copies torchtitan's ``gdn_split_in_proj`` local_compile region in the shared
Gated DeltaNet (``torchtitan.models.common.attention.gdn._split_in_proj_with_grad``
and ``_split_in_proj_no_grad``, the same function compiled with different
Inductor options). ``GDN.in_proj``'s output rows are grouped by key head::

    projected_TC  per key head [q K | k K | v E | z E | a R | b R]
    mixed_qkv_TQ  [q of every key head | k of every key head | v of every key head]
    a_TH, b_TH    [T, H]
    gate_THV      z as [T, H, V]

The four outputs are contiguous copies.

Dims: T tokens (dynamic), G key heads, K key head dim, H value heads, V value
head dim. Derived: R = H / G value heads per key head, E = R * V value
channels per key head, P = 2 * K + 2 * E + 2 * R channels per key head (the
sum of ``split_sizes``), C = G * P, Q = 2 * G * K + H * V. ``MODEL_DIMS`` lists
the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gdn_split_in_proj``).
    - TRITON: a hand-written Triton kernel (``kernels/triton/gdn_split_in_proj``),
      one launch forward for the four outputs and one backward, copying
      each key head's sections as contiguous runs. Bitwise with native.
      1.07x to 2.5x INDUCTOR_TRITON's speed at every model's dims (4k to
      64k tokens), 84% to 90% of the DRAM roofline each way at 64k tokens.
      Takes any T (1 included), any positive split_sizes, bf16, fp16 or
      fp32 and any strides; other inputs raise ``ValueError``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.gdn_split_in_proj import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.gdn_split_in_proj import (
    gdn_split_in_proj as _triton_gdn_split_in_proj,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, including observed tensor-parallel cases.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 0.8B": {"G": 16, "H": 16, "K": 128, "V": 128},
    "Qwen3.5 2B": {"G": 16, "H": 16, "K": 128, "V": 128},
    "Qwen3.5 4B": {"G": 16, "H": 32, "K": 128, "V": 128},
    "Qwen3.5 9B": {"G": 16, "H": 32, "K": 128, "V": 128},
    "Qwen3.5 27B": {"G": 16, "H": 48, "K": 128, "V": 128},
    "Qwen3.5 35B-A3B": {"G": 16, "H": 32, "K": 128, "V": 128},
    "Qwen3.5 122B-A10B": {"G": 16, "H": 64, "K": 128, "V": 128},
    "Qwen3.5 397B-A17B": {"G": 16, "H": 64, "K": 128, "V": 128},
    "Qwen3.6 27B": {"G": 16, "H": 48, "K": 128, "V": 128},
    "Qwen3.6 27B (TP4)": {"G": 4, "H": 12, "K": 128, "V": 128},
    "Qwen3.6 35B-A3B": {"G": 16, "H": 32, "K": 128, "V": 128},
    "Qwen3.6 35B-A3B (TP2)": {"G": 8, "H": 16, "K": 128, "V": 128},
    "Qwen3.8 27B": {"G": 16, "H": 48, "K": 128, "V": 128},
    "Qwen3.8 27B (TP4)": {"G": 4, "H": 12, "K": 128, "V": 128},
    "Qwen3.8 2.4T-A95B": {"G": 16, "H": 128, "K": 128, "V": 128},
    "Qwen3.8 2.4T-A95B (TP4)": {"G": 4, "H": 32, "K": 128, "V": 128},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Copies only.
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Copies only.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_gdn_split_in_proj(
    projected_TC: torch.Tensor,
    split_sizes: list[int],
    value_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    num_tokens = projected_TC.shape[0]
    grouped_TGP = projected_TC.unflatten(-1, (-1, sum(split_sizes)))
    query_TGK, key_TGK, value_TGE, gate_TGE, a_TGR, b_TGR = grouped_TGP.split(
        split_sizes, dim=-1
    )
    mixed_qkv_TQ = torch.cat(
        [query_TGK.flatten(1), key_TGK.flatten(1), value_TGE.flatten(1)], dim=-1
    )
    gate_THV = gate_TGE.reshape(num_tokens, -1, value_head_dim)
    return (
        mixed_qkv_TQ,
        a_TGR.flatten(1).contiguous(),
        b_TGR.flatten(1).contiguous(),
        gate_THV.contiguous(),
    )


def gdn_split_in_proj(
    projected_TC: torch.Tensor,
    split_sizes: list[int],
    value_head_dim: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split GDN's key-head-grouped in_proj output into q|k|v, a, b and the gate.

    Args:
        projected_TC: ``GDN.in_proj``'s output, ``[T, C]``, rows grouped by key
            head as ``[q K | k K | v E | z E | a R | b R]``.
        split_sizes: ``[K, K, E, E, R, R]``, one key head's channels.
        value_head_dim: V.
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        ``(mixed_qkv_TQ, a_TH, b_TH, gate_THV)``, contiguous, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_gdn_split_in_proj(projected_TC, split_sizes, value_head_dim)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        return _triton_gdn_split_in_proj(projected_TC, split_sizes, value_head_dim)
    return _INDUCTOR_TRITON_REGION(projected_TC, split_sizes, value_head_dim)
