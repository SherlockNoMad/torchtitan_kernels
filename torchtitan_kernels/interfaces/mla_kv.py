# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLA K/V materialization: per-head keys and values from packed KV and a shared key.

Copies torchtitan's ``mla_kv`` local_compile region
(``torchtitan.models.common.attention.mla.materialize_mla_kv``): split each
head's packed KV into its nope key and value, and append the head-shared
rope key to every head's nope key::

    k_nope_THN, v_THV = split(kv_THP, [N, V])
    k_THK = cat([k_nope_THN, k_shared_TR.unsqueeze(1).expand(-1, H, -1)], -1)

``q_THK`` gives only its width ``K = N + R`` (it takes no gradient here).
``v_THV`` is a view of ``kv_THP``. DeepSeek-V3, Kimi K2.7 and Kimi K3 run it
(``MLAAttention`` and its context-parallel variants). Under Ulysses context
parallelism (Kimi K3's long-context recipes, ``UlyssesMLAAttention``) a rank
holds H / CP heads, and ``q_THK`` and ``kv_THP`` are the two column slices of
the packed ``[T, H / CP, K + P]`` all-to-all output, so ``kv_THP`` is a view
with row stride ``K + P`` and offset ``K``.

Dims: T tokens (dynamic), H heads, N nope key columns, R shared key columns,
V value columns, K = N + R, P = N + V packed KV columns. ``MODEL_DIMS`` lists
the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels, frozen
      (``kernels/inductor_triton/mla_kv``), of ``native_mla_kv_by_nope_dim``;
      the values are a view of ``kv_THP``, as native's.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.mla_kv import (
    REGION as _INDUCTOR_TRITON_REGION,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V3 16B": {"H": 16, "N": 128, "R": 64, "V": 128},
    "DeepSeek-V3 236B": {"H": 128, "N": 128, "R": 64, "V": 128},
    "DeepSeek-V3 671B": {"H": 128, "N": 128, "R": 64, "V": 128},
    "Kimi K2.7 moonlight-16B-A3B": {"H": 16, "N": 128, "R": 64, "V": 128},
    "Kimi K2.7 Kimi-VL-A3B": {"H": 16, "N": 128, "R": 64, "V": 128},
    "Kimi K2.7 Kimi-K2.5": {"H": 64, "N": 128, "R": 64, "V": 128},
    "Kimi K3 Kimi-K3": {"H": 96, "N": 128, "R": 64, "V": 128},
    # Ulysses CP: each rank's 96 / CP heads (torchtitan_recipes' Kimi K3 runs
    # CP 4, 8, 16 and 32).
    "Kimi K3 Kimi-K3, Ulysses CP 4": {"H": 24, "N": 128, "R": 64, "V": 128},
    "Kimi K3 Kimi-K3, Ulysses CP 8": {"H": 12, "N": 128, "R": 64, "V": 128},
    "Kimi K3 Kimi-K3, Ulysses CP 16": {"H": 6, "N": 128, "R": 64, "V": 128},
    "Kimi K3 Kimi-K3, Ulysses CP 32": {"H": 3, "N": 128, "R": 64, "V": 128},
}


def model_layout(model: str) -> str:
    """How ``model`` (a ``MODEL_DIMS`` key) lays out the op's inputs:
    ``"ulysses_slice"`` (Ulysses CP: ``kv_THP`` a column slice of the packed
    q/kv all-to-all output, ``k_shared_TR`` contiguous), ``"kv_lora_slice"``
    (Kimi K3 without CP: ``k_shared_TR`` the last R columns of wkv_a's
    ``[T, 512 + R]`` output) or ``"contiguous"``."""
    if "Ulysses CP" in model:
        return "ulysses_slice"
    return "kv_lora_slice" if model.startswith("Kimi K3") else "contiguous"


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


def native_mla_kv(
    q_THK: torch.Tensor, kv_THP: torch.Tensor, k_shared_TR: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    nope_head_dim = q_THK.shape[-1] - k_shared_TR.shape[-1]
    return native_mla_kv_by_nope_dim(kv_THP, k_shared_TR, nope_head_dim)


def native_mla_kv_by_nope_dim(
    kv_THP: torch.Tensor, k_shared_TR: torch.Tensor, nope_head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``native_mla_kv`` with the query's width given as ``nope_head_dim``
    (the query takes no gradient); the function ``inductor_triton`` generates."""
    value_head_dim = kv_THP.shape[-1] - nope_head_dim
    k_nope_THN, v_THV = torch.split(kv_THP, [nope_head_dim, value_head_dim], dim=-1)
    k_shared_THR = k_shared_TR.unsqueeze(1).expand(-1, k_nope_THN.shape[1], -1)
    k_THK = torch.cat((k_nope_THN, k_shared_THR), dim=-1)
    return k_THK, v_THV


def mla_kv(
    q_THK: torch.Tensor,
    kv_THP: torch.Tensor,
    k_shared_TR: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize per-head keys and values from packed KV and a shared key.

    Args:
        q_THK: The query, ``[T, H, N + R]``; only its width is read.
        kv_THP: The up-projected packed KV, ``[T, H, N + V]``: each head's
            nope key columns, then its value columns.
        k_shared_TR: The rope key shared by all heads, ``[T, R]``.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        The keys ``[T, H, N + R]`` and the values ``[T, H, V]`` (a view of
        ``kv_THP``), forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_mla_kv(q_THK, kv_THP, k_shared_TR)
    _NUMERICS[backend].check()
    nope_head_dim = q_THK.shape[-1] - k_shared_TR.shape[-1]
    return _INDUCTOR_TRITON_REGION(kv_THP, k_shared_TR, nope_head_dim)
