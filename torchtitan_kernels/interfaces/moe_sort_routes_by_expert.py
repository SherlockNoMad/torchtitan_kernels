# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sort MoE routes by expert: the expert-major rows and each route's row.

Copies torchtitan's ``moe_sort_routes_by_expert`` kernel override point
(``torchtitan.models.common.moe.token_dispatcher._sort_routes_by_expert``).
Every token dispatcher calls it before the experts run (the all-to-all
dispatcher before its all-to-all), so every MoE model runs it:
``argsort(topk_expert_ids_TK.view(-1), stable=True)`` lists the N = T * K
routes (route ``t * K + k``) by ascending expert id, ties by ascending route;
row n of the result is a copy of the token of the n-th route, and
``row_of_route_N`` is that permutation's inverse.

Dims: T tokens of this rank (dynamic; under EP each rank sorts its own tokens'
routes), D the model dim, K experts per token (top-k), E routed experts (only
the sort keys' width, ``expert_ids_sort_dtype``, depends on it). D, K and E
don't shard. ``MODEL_DIMS`` lists the fixed dims of each model that runs the
op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/moe_sort_routes_by_expert``): native's stable sort,
      then a token-major copy that reads each token once, and a token-major
      backward that adds each token's rows in native's order and rounding,
      without native's second sort. Bitwise with native on GB300 (sm_103) with
      torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs
      can change native's order. Nothing checks the target at run time.
      Inputs the kernels don't take raise ``ValueError``. Default: a kernel
      override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.moe_sort_routes_by_expert import (
    moe_sort_routes_by_expert as _triton_moe_sort_routes_by_expert,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#4,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor: the MoE layers' input dim, top-k and routed
# experts. A multimodal flavor's MoE layers have its text flavor's dims.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek V3 16B": {"D": 2048, "K": 6, "E": 64},
    "DeepSeek V3 236B": {"D": 5120, "K": 6, "E": 160},
    "DeepSeek V3 671B": {"D": 7168, "K": 8, "E": 256},
    "DeepSeek V4 deepseek_v4_flash": {"D": 4096, "K": 6, "E": 256},
    "DeepSeek V4 deepseek_v4_pro": {"D": 7168, "K": 6, "E": 384},
    "gpt-oss 20b": {"D": 2880, "K": 4, "E": 32},
    "gpt-oss 120b": {"D": 2880, "K": 4, "E": 128},
    "Inkling 2 2-small": {"D": 4608, "K": 8, "E": 384},
    "Inkling 2 2-mini": {"D": 2304, "K": 8, "E": 128},
    "Kimi K2.7 moonlight-16B-A3B": {"D": 2048, "K": 6, "E": 64},
    "Kimi K2.7 Kimi-VL-A3B": {"D": 2048, "K": 6, "E": 64},
    "Kimi K2.7 Kimi-K2.5": {"D": 7168, "K": 8, "E": 384},
    "Kimi K3 Kimi-K3": {"D": 3584, "K": 16, "E": 896},
    "Kimi K3.1 Kimi-K3.1-Pro": {"D": 3584, "K": 16, "E": 896},
    "Muse Spark 816B-A42B": {"D": 4096, "K": 8, "E": 256},
    "Qwen3 30B-A3B": {"D": 2048, "K": 8, "E": 128},
    "Qwen3 235B-A22B": {"D": 4096, "K": 8, "E": 128},
    "Qwen3.5 35B-A3B": {"D": 2048, "K": 8, "E": 256},
    "Qwen3.5 122B-A10B": {"D": 3072, "K": 8, "E": 256},
    "Qwen3.5 397B-A17B": {"D": 4096, "K": 10, "E": 512},
    "Qwen3.6 35B-A3B": {"D": 2048, "K": 8, "E": 256},
    "Qwen3.8 2.4T-A95B": {"D": 8192, "K": 10, "E": 512},
    "Qwen3.8 Flash Next 125B-A6B": {"D": 2560, "K": 10, "E": 512},
    "Qwen4-MoE 35B-A3B": {"D": 2048, "K": 8, "E": 256},
}


def expert_ids_sort_dtype(num_experts: int) -> torch.dtype:
    """The sort-key dtype torchtitan's dispatcher picks for E experts: the
    narrowest integer type that holds every id (the order doesn't depend on
    it)."""
    if num_experts <= 256:
        return torch.uint8
    if num_experts <= 2**15:
        return torch.int16
    return torch.int64


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

_NUMERICS: dict[str, Numerics] = {
    # Batch invariant: a token's rows are copies, and its gradient adds its own
    # K rows in the order of their experts.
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
# verification/records/moe_sort_routes_by_expert.json.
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


def _inverse_permutation(perm_R: torch.Tensor) -> torch.Tensor:
    """The permutation that undoes ``perm_R``: ``x[perm_R][inv_R] == x``."""
    positions_R = torch.arange(
        perm_R.shape[0], device=perm_R.device, dtype=perm_R.dtype
    )
    return torch.empty_like(perm_R).scatter_(0, perm_R, positions_R)


def native_moe_sort_routes_by_expert(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    *,
    expert_ids_sort_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's function."""
    top_k = topk_expert_ids_TK.shape[1]
    route_indices_experts_sorted_N = torch.argsort(
        topk_expert_ids_TK.view(-1).to(expert_ids_sort_dtype), stable=True
    )
    routed_input_ND = x_TD[route_indices_experts_sorted_N // top_k]
    return routed_input_ND, _inverse_permutation(route_indices_experts_sorted_N)


def moe_sort_routes_by_expert(
    x_TD: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    *,
    expert_ids_sort_dtype: torch.dtype,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group the routes' tokens by expert and record each route's row.

    Args:
        x_TD: The tokens, ``[T, D]`` (bf16 in training); may require grad.
        topk_expert_ids_TK: Each token's experts, ``[T, K]`` int64,
            contiguous.
        expert_ids_sort_dtype: An integer dtype that holds every expert id:
            the sort keys' width, not the order (``expert_ids_sort_dtype(E)``
            is torchtitan's choice).
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        ``(routed_input_ND, row_of_route_N)``: ``routed_input_ND[n] =
        x_TD[perm[n] // K]`` in ``x_TD``'s dtype, with ``perm`` the routes by
        ascending expert id, ties by ascending route, and ``row_of_route_N``
        the int64 inverse of ``perm``. ``x_TD``'s gradient adds each token's K
        rows of the output gradient in ascending row order, rounding to its
        dtype after each add (for D <= 32, in float32 and rounding once). The
        numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_moe_sort_routes_by_expert(
            x_TD, topk_expert_ids_TK, expert_ids_sort_dtype=expert_ids_sort_dtype
        )
    _NUMERICS[backend].check()
    return _triton_moe_sort_routes_by_expert(
        x_TD, topk_expert_ids_TK, expert_ids_sort_dtype=expert_ids_sort_dtype
    )
