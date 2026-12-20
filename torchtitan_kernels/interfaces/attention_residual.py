# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention residual: ``sum_N softmax_N(rms_norm(v_TND) . (g_D * w_D)) * v_TND``.

Copies torchtitan's ``attention_residual`` local_compile region in Kimi K3
(``kimi_k3.model.AttentionResidual.__call__``), which Kimi K3.1 reuses: a
layer's input as an attention over the block-residual entries, in fp32. The
values ``v_TND`` are the block residual with the current partial block, if
any, appended as the last entry. Each entry's score is its RMS-normalized
value dotted with the residual RMSNorm's weight ``g_D`` times the residual
projection's weight ``w_D``; the softmax over entries weights the raw values.
The output is cast back to the values' dtype.

torchtitan passes the residual projection (a ``Linear``, ``D -> 1``, no bias)
and RMSNorm modules; they are always those two types, so this op takes their
weights and the norm's eps instead.

Dims: T tokens (dynamic), N block-residual entries (dynamic: grows by one per
block of layers, 2 to 9 values in Kimi K3 and K3.1), D model dim.
``MODEL_DIMS`` lists the fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels (``kernels/triton/attention_residual``)
      that add, round and order every reduction as ATen's kernels do for
      native: its row sums over D, warp softmax, sum over the entries and the
      score weight's sum over rows. Bitwise with native on GB300 (sm_103) with
      torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs
      can change native's order. Nothing checks the target at run time.
      Inputs the kernels don't take run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.attention_residual import (
    covers as _triton_covers,
    attention_residual as _triton_attention_residual,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Kimi K3 Kimi-K3": {"D": 7168},
    "Kimi K3.1 Kimi-K3.1-Pro": {"D": 7168},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

# Not batch invariant: with a few tokens (2 of 129), eager's fp32 reductions
# over D schedule differently and change the scores' bits.
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above, so batch variant as native is: below 16
    # rows (tokens x entries) the row sums' layout changes.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/attention_residual.json.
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


def native_attention_residual(
    partial_block_TD: torch.Tensor | None,
    block_residual_TND: torch.Tensor,
    projection_weight_1D: torch.Tensor,
    norm_weight_D: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    values_TND = (
        block_residual_TND
        if partial_block_TD is None
        else torch.cat((block_residual_TND, partial_block_TD.unsqueeze(1)), dim=1)
    )
    values_float_TND = values_TND.float()
    variance_TN1 = values_float_TND.pow(2).mean(dim=-1, keepdim=True)
    keys_TND = values_float_TND * torch.rsqrt(variance_TN1 + eps)
    score_weight_D = norm_weight_D.float() * projection_weight_1D.squeeze(0).float()
    scores_TN = (keys_TND * score_weight_D).sum(dim=-1)
    probs_TN1 = torch.softmax(scores_TN, dim=-1).unsqueeze(-1)
    output_TD = (probs_TN1 * values_float_TND).sum(dim=1)
    return output_TD.to(values_TND.dtype)


def attention_residual(
    partial_block_TD: torch.Tensor | None,
    block_residual_TND: torch.Tensor,
    projection_weight_1D: torch.Tensor,
    norm_weight_D: torch.Tensor,
    *,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Attend over the block-residual entries, in fp32.

    Args:
        partial_block_TD: The current partial block, ``[T, D]``, appended as
            the last entry; None in a block's first layer, whose input
            closed the previous block.
        block_residual_TND: The block residual, ``[T, N, D]`` (N: the entries
            so far).
        projection_weight_1D: The residual projection's weight, ``[1, D]``.
        norm_weight_D: The residual RMSNorm's weight, ``[D]``.
        eps: The residual RMSNorm's eps.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The softmax-weighted sum of the entries, ``[T, D]``, in the entries'
        dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_attention_residual(
            partial_block_TD,
            block_residual_TND,
            projection_weight_1D,
            norm_weight_D,
            eps=eps,
        )
    _NUMERICS[backend].check()
    if not _triton_covers(
        partial_block_TD, block_residual_TND, projection_weight_1D, norm_weight_D
    ):
        # Inputs the kernels don't take: native, which is bitwise with itself.
        return native_attention_residual(
            partial_block_TD,
            block_residual_TND,
            projection_weight_1D,
            norm_weight_D,
            eps=eps,
        )
    return _triton_attention_residual(
        partial_block_TD,
        block_residual_TND,
        projection_weight_1D,
        norm_weight_D,
        eps=eps,
    )
