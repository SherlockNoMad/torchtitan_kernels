# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MoE load-balance statistics: per-expert routing counts and score sums.

``counts_E = sum_t routing_map_TE.float()`` and
``prob_sums_E = sum_t (scores_TE / max(sum_e |scores_TE|, 1e-12)) * ~padding_mask_T``
(no mask when ``padding_mask_T`` is None).

Copies torchtitan's ``moe_aux_loss`` local_compile region
(``torchtitan.models.common.moe.moe._microbatch_load_balance_local_stats``):
the local token sums of ``MicrobatchWiseLoadBalanceLoss`` (DeepSeek-V3 Sec
2.1.2, Eqs 18-19), before they are all-reduced over the axes that shard tokens.
The counts take no gradient; the score sums carry the router gradient.

Dims: T tokens (dynamic), E routed experts. ``MODEL_DIMS`` lists the fixed dims
of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/microbatch_load_balance_local_stats``), one pass over
      the tokens each way, that add each token's norm and the sums over
      tokens in the order of ATen's reductions and divide as ATen does.
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.microbatch_load_balance_local_stats import (
    covers as _triton_covers,
    microbatch_load_balance_local_stats as _triton_microbatch_load_balance_local_stats,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1): the flavors whose MoE layers
# use the micro-batch-wise auxiliary loss.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V3 16B": {"E": 64},
    "DeepSeek-V3 236B": {"E": 160},
    "DeepSeek-V3 671B": {"E": 256},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    # Both statistics sum over tokens, so they are not batch invariant.
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record,
# verification/records/microbatch_load_balance_local_stats.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _backward_kernel (backward at
    # DeepSeek-V3 671B @ 1 tokens): ptxv can't check it: error: Error: sass 0x1c60:
    # FFMA2 operand UR4.F32x2.HI_LO.NP not modeled `FADD2 R32, -R32.F32x2.HI_LO,
    # UR4.F32x2.HI_LO.NP`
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


def native_microbatch_load_balance_local_stats(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    counts_E = routing_map_TE.to(scores_TE.dtype).sum(dim=0)
    probs_TE = torch.nn.functional.normalize(scores_TE, p=1, dim=-1)
    if padding_mask_T is not None:
        probs_TE = probs_TE * ~padding_mask_T.unsqueeze(-1)
    return counts_E, probs_TE.sum(dim=0)


def microbatch_load_balance_local_stats(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert routing counts and L1-normalized score sums over tokens.

    Args:
        scores_TE: The router scores, ``[T, E]`` fp32, non-negative.
        routing_map_TE: The routing map with padding masked out, ``[T, E]``
            bool.
        padding_mask_T: True for padding tokens, ``[T]`` bool, or None.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(counts_E, prob_sums_E)``, ``[E]`` each in the scores' dtype, forward
        and backward (``counts_E`` takes no gradient), with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_microbatch_load_balance_local_stats(
            scores_TE, routing_map_TE, padding_mask_T
        )
    _NUMERICS[backend].check()
    if not _triton_covers(scores_TE, routing_map_TE, padding_mask_T):
        # Inputs the kernels don't take: native, which is bitwise with itself.
        return native_microbatch_load_balance_local_stats(
            scores_TE, routing_map_TE, padding_mask_T
        )
    return _triton_microbatch_load_balance_local_stats(
        scores_TE, routing_map_TE, padding_mask_T
    )
