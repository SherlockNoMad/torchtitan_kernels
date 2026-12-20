# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GDN split of two in_proj GEMM outputs: ``(mixed_qkv_TQ, a_TH, b_TH, gate_THV)``.

Copies torchtitan's ``gdn_split_in_proj`` local_compile region in Qwen3.8
Flash Next's GDN, whose ``in_proj`` is two GEMMs
(``torchtitan.models.qwen3_8_flash_next.gdn.SplitInProjGDN._split_projections_with_grad``
and ``_split_projections_no_grad``, the same function compiled with different
Inductor options). Each GEMM's output rows are grouped by key head::

    projection_TQ  per key head [q K | k K | v E]
    gates_TZ       per key head [z E | a R | b R]
    mixed_qkv_TQ   [q of every key head | k of every key head | v of every key head]
    a_TH, b_TH     [T, H]
    gate_THV       z as [T, H, V]

The same outputs as ``gdn_split_in_proj`` on the interleaved single-GEMM
layout. The four outputs are contiguous copies.

Dims: T tokens (dynamic), G key heads, K key head dim, H value heads, V value
head dim. Derived: R = H / G value heads per key head, E = R * V value
channels per key head, Q = 2 * G * K + H * V, Z = H * V + 2 * H.
``MODEL_DIMS`` lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/gdn_split_projections``).
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.inductor_triton.gdn_split_projections import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8-Flash-Next 125B-A6B-text": {"G": 16, "H": 48, "K": 128, "V": 128},
    "Qwen4 35B-A3B": {"G": 16, "H": 32, "K": 128, "V": 128},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/gdn_split_projections.json.
_SAFETY: dict[str, Safety] = {
    Backend.INDUCTOR_TRITON.value: Safety(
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


def native_gdn_split_projections(
    projection_TQ: torch.Tensor,
    gates_TZ: torch.Tensor,
    split_sizes: list[int],
    value_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    num_tokens = projection_TQ.shape[0]
    q_size, k_size, v_size, z_size, a_size, b_size = split_sizes
    query_TGK, key_TGK, value_TGE = projection_TQ.unflatten(
        -1, (-1, q_size + k_size + v_size)
    ).split([q_size, k_size, v_size], dim=-1)
    gate_TGE, a_TGR, b_TGR = gates_TZ.unflatten(
        -1, (-1, z_size + a_size + b_size)
    ).split([z_size, a_size, b_size], dim=-1)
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


def gdn_split_projections(
    projection_TQ: torch.Tensor,
    gates_TZ: torch.Tensor,
    split_sizes: list[int],
    value_head_dim: int,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split GDN's two key-head-grouped in_proj outputs into q|k|v, a, b and the gate.

    Args:
        projection_TQ: The q, k, v GEMM's output, ``[T, Q]``, rows grouped by
            key head as ``[q K | k K | v E]``.
        gates_TZ: The z, a, b GEMM's output, ``[T, Z]``, rows grouped by key
            head as ``[z E | a R | b R]``.
        split_sizes: ``[K, K, E, E, R, R]``, one key head's channels.
        value_head_dim: V.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``(mixed_qkv_TQ, a_TH, b_TH, gate_THV)``, contiguous, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    args = (projection_TQ, gates_TZ, split_sizes, value_head_dim)
    if backend == Backend.NATIVE.value:
        return native_gdn_split_projections(*args)
    _NUMERICS[backend].check()
    return _INDUCTOR_TRITON_REGION(*args)
