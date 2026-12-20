# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V3 group-limited expert selection: top-k experts of the best groups.

Copies torchtitan's ``deepseek_v3_group_limited_topk`` kernel override point
(``torchtitan.models.deepseek_v3.moe._group_limited_topk``), which
``DeepSeekV3Router`` runs when the flavor sets expert groups. With ``s_TE =
scores_TE + expert_bias_E`` (``scores_TE`` alone without a bias), the E
experts form G contiguous groups of P = E / G; a group's score is the sum of
its two largest ``s``; each token keeps the L best groups and returns the ids
of the K largest ``s`` among their experts.

Both choices are ``torch.topk(..., sorted=False)``. On CUDA it breaks ties at
the k-th value toward the smaller index and returns the ids above the k-th
value in ascending order, then the ids equal to it. The MoE combine sums a
token's routes in this column order, so another order of the same experts
changes its rounding.

Dims: T tokens (dynamic), E routed experts, G expert groups, L groups kept per
token, K experts per token. None of them shards: the router runs on each
rank's tokens. ``MODEL_DIMS`` lists the fixed dims of each model that runs the
op; DeepSeek V3 16B sets no groups and doesn't.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: a hand-written Triton kernel
      (``kernels/triton/deepseek_v3_group_limited_topk``): the whole selection
      in one pass over the scores, ordering values as ATen's CUDA topk does.
      Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernel doesn't take raise ``ValueError``. Default: torchtitan's
      kernel override passes no ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.deepseek_v3_group_limited_topk import (
    deepseek_v3_group_limited_topk as _triton_deepseek_v3_group_limited_topk,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#6,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor. The router scores in float32 (sigmoid), and the
# load-balancing expert bias, float32 ``[E]``, is always set.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek V3 236B": {"E": 160, "G": 8, "L": 3, "K": 6},
    "DeepSeek V3 671B": {"E": 256, "G": 8, "L": 4, "K": 8},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.TRITON.value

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
# verification/records/deepseek_v3_group_limited_topk.json.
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


def native_deepseek_v3_group_limited_topk(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    *,
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    scores_for_choice_TE = (
        scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
    )
    scores_TGP = scores_for_choice_TE.unflatten(-1, (num_expert_groups, -1))
    top2_scores_TGQ = scores_TGP.topk(2, dim=-1).values
    group_scores_TG = top2_scores_TGQ.sum(dim=-1)
    selected_group_ids_TL = torch.topk(
        group_scores_TG,
        k=num_limited_groups,
        dim=-1,
        sorted=False,
    ).indices
    unselected_groups_TG = torch.ones_like(group_scores_TG, dtype=torch.bool)
    unselected_groups_TG.scatter_(-1, selected_group_ids_TL, False)
    scores_for_choice_TE = scores_TGP.masked_fill(
        unselected_groups_TG.unsqueeze(-1), float("-inf")
    ).flatten(-2)
    return torch.topk(
        scores_for_choice_TE,
        k=top_k,
        dim=-1,
        sorted=False,
    ).indices


def deepseek_v3_group_limited_topk(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    *,
    num_expert_groups: int,
    num_limited_groups: int,
    top_k: int,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Pick each token's top-k experts from its best-scoring expert groups.

    Args:
        scores_TE: The router's scores, ``[T, E]`` float32.
        expert_bias_E: The load-balancing bias, ``[E]`` float32, or None.
        num_expert_groups: G; E is a multiple of it, with at least 2 experts
            per group.
        num_limited_groups: L, the groups kept per token.
        top_k: K, the experts per token.
        backend: ``"triton"`` (default) or ``"native"``.

    Returns:
        The expert ids, ``[T, K]`` int64, in ``torch.topk(sorted=False)``'s
        column order on CUDA; they carry no gradient. The numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    kwargs = dict(
        num_expert_groups=num_expert_groups,
        num_limited_groups=num_limited_groups,
        top_k=top_k,
    )
    if backend == Backend.NATIVE.value:
        return native_deepseek_v3_group_limited_topk(scores_TE, expert_bias_E, **kwargs)
    _NUMERICS[backend].check()
    return _triton_deepseek_v3_group_limited_topk(scores_TE, expert_bias_E, **kwargs)
