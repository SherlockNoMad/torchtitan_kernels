# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MoE token combine: each token's K expert outputs, weighted by score and summed.

``out_TD[t] = sum_k(routed_output_ND[row_of_route_N[t * K + k]] *
topk_scores_TK[t, k]).to(output_dtype)``: ``routed_output_ND`` holds the
N = T * K expert outputs in expert-sorted order, and ``row_of_route_N`` (a
permutation of ``range(N)``) gives the row of route ``t * K + k``. The
products and the sum over K are fp32, rounded once to ``output_dtype``.
Backward returns the gradients of ``routed_output_ND`` and of
``topk_scores_TK`` (the router's).

Implements torchtitan's ``moe_weighted_gather_sum`` kernel override
(``models.common.moe.token_dispatcher._weighted_gather_sum``, the combine of
the local and all-to-all token dispatchers)::

    --override moe_weighted_gather_sum:torchtitan_kernels.interfaces.moe_weighted_gather_sum.moe_weighted_gather_sum

Dims: T tokens (dynamic), K routes per token (top-k), N = T * K routes, D the
routed experts' width. ``MODEL_DIMS`` lists the fixed dims of each model that
runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/moe_weighted_gather_sum``) with the K-sum and the
      scores' gradient's sum over D in ATen's orders. Bitwise with native on
      GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Default.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.moe_weighted_gather_sum import (
    moe_weighted_gather_sum as _triton_moe_weighted_gather_sum,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#2,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor. EP and TP leave D and K whole: with TP the
# routed branch shards tokens (T), and the combine all-to-all brings each
# local token's K rows back. Muse Spark's D is its pooled expert width.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek V3 16B": {"D": 2048, "K": 6},
    "DeepSeek V3 236B": {"D": 5120, "K": 6},
    "DeepSeek V3 671B": {"D": 7168, "K": 8},
    "DeepSeek V4 deepseek_v4_flash": {"D": 4096, "K": 6},
    "DeepSeek V4 deepseek_v4_pro": {"D": 7168, "K": 6},
    "gpt-oss 20b": {"D": 2880, "K": 4},
    "gpt-oss 120b": {"D": 2880, "K": 4},
    "Inkling 2 2-mini": {"D": 2304, "K": 8},
    "Inkling 2 2-small": {"D": 4608, "K": 8},
    "Kimi K2.7 moonlight-16B-A3B": {"D": 2048, "K": 6},
    "Kimi K2.7 Kimi-VL-A3B": {"D": 2048, "K": 6},
    "Kimi K2.7 Kimi-K2.5": {"D": 7168, "K": 8},
    "Kimi K3 Kimi-K3": {"D": 3584, "K": 16},
    "Kimi K3.1 Kimi-K3.1-Pro": {"D": 3584, "K": 16},
    "Muse Spark 816B-A42B": {"D": 4096, "K": 8},
    "Qwen3 30B-A3B": {"D": 2048, "K": 8},
    "Qwen3 235B-A22B": {"D": 4096, "K": 8},
    "Qwen3.5 35B-A3B": {"D": 2048, "K": 8},
    "Qwen3.5 122B-A10B": {"D": 3072, "K": 8},
    "Qwen3.5 397B-A17B": {"D": 4096, "K": 10},
    "Qwen3.6 35B-A3B": {"D": 2048, "K": 8},
    "Qwen3.8 2.4T-A95B": {"D": 8192, "K": 10},
    "Qwen3.8 Flash Next 125B-A6B": {"D": 2560, "K": 10},
    "Qwen4-MoE 35B-A3B": {"D": 2048, "K": 8},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

# The router's gradient sums over D in ATen's row order, which changes with
# fewer than 16 rows (T * K < 16).
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above, so batch invariant only where native is;
    # it raises below 16 rows, where native's order changes.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/moe_weighted_gather_sum.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _forward_kernel (forward at
    # DeepSeek V3 16B @ 129 tokens): ptxv can't check it: error: Error: sass 0x0950:
    # FFMA2 operand R34.F32x2.HI_LO.NP not modeled `FADD2 R34, R2.F32x2.HI_LO,
    # -R34.F32x2.HI_LO.NP`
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


class _PermuteRows(torch.autograd.Function):
    """``out[i] = x[perm[i]]`` for a permutation ``perm``; backward gathers
    by the inverse permutation (torchtitan's ``_PermuteRows``)."""

    @staticmethod
    def forward(ctx, x_RD: torch.Tensor, perm_R: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(perm_R)
        return x_RD[perm_R]

    @staticmethod
    def backward(ctx, grad_RD: torch.Tensor):
        (perm_R,) = ctx.saved_tensors
        return grad_RD[_inverse_permutation(perm_R)], None


def _inverse_permutation(perm_R: torch.Tensor) -> torch.Tensor:
    positions_R = torch.arange(
        perm_R.shape[0], device=perm_R.device, dtype=perm_R.dtype
    )
    return torch.empty_like(perm_R).scatter_(0, perm_R, positions_R)


def native_moe_weighted_gather_sum(
    routed_output_ND: torch.Tensor,
    *,
    topk_scores_TK: torch.Tensor,
    row_of_route_N: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    rows_TKD = _PermuteRows.apply(routed_output_ND, row_of_route_N).unflatten(
        0, topk_scores_TK.shape
    )
    return (rows_TKD * topk_scores_TK.float().unsqueeze(-1)).sum(dim=1).to(output_dtype)


def moe_weighted_gather_sum(
    routed_output_ND: torch.Tensor,
    *,
    topk_scores_TK: torch.Tensor,
    row_of_route_N: torch.Tensor,
    output_dtype: torch.dtype,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Weight each token's routed expert outputs by its scores and sum them.

    Args:
        routed_output_ND: The expert outputs in expert-sorted order, ``[N, D]``.
        topk_scores_TK: Each token's routing scores, ``[T, K]``.
        row_of_route_N: The row of ``routed_output_ND`` for route ``t * K +
            k``, ``[N]`` int64, a permutation of ``range(N)``.
        output_dtype: The output's dtype.
        backend: ``"triton"`` or ``"native"``.

    Returns:
        ``[T, D]`` in ``output_dtype``: the score-weighted sum of each token's
        rows in fp32, rounded once, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_moe_weighted_gather_sum(
            routed_output_ND,
            topk_scores_TK=topk_scores_TK,
            row_of_route_N=row_of_route_N,
            output_dtype=output_dtype,
        )
    _NUMERICS[backend].check()
    return _triton_moe_weighted_gather_sum(
        routed_output_ND,
        topk_scores_TK=topk_scores_TK,
        row_of_route_N=row_of_route_N,
        output_dtype=output_dtype,
    )
