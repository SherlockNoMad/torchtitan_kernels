# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mask the routes of padding tokens: expert id -1, score 0.

Copies torchtitan's ``dist_moe_padded_route_mask`` local_compile region
(``torchtitan.models.common.dist_moe.routed_experts._mask_padded_routes``).

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/mask_padded_routes``). Default.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.mask_padded_routes import (
    REGION as _INDUCTOR_TRITON_REGION,
)


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.INDUCTOR_TRITON.value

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


def native_mask_padded_routes(
    topk_expert_ids_TK: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    padding_mask_T: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    padding_mask_TK = padding_mask_T.unsqueeze(-1)
    return (
        topk_expert_ids_TK.masked_fill(padding_mask_TK, -1),
        topk_scores_TK.masked_fill(padding_mask_TK, 0.0),
    )


def mask_padded_routes(
    topk_expert_ids_TK: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    padding_mask_T: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give padding tokens' routes expert id -1 and score 0.

    Args:
        topk_expert_ids_TK: Each token's top-k expert ids, ``[T, K]``.
        topk_scores_TK: Their scores, ``[T, K]``; may require grad.
        padding_mask_T: True for padding tokens, ``[T]`` bool.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``(ids, scores)``, masked; the scores' gradient is masked the same
        way. The numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    _NUMERICS[backend].check()
    if backend == Backend.NATIVE.value:
        return native_mask_padded_routes(
            topk_expert_ids_TK, topk_scores_TK, padding_mask_T
        )
    ids_TK, scores_TK = _INDUCTOR_TRITON_REGION(
        topk_expert_ids_TK, topk_scores_TK, padding_mask_T
    )
    return ids_TK, scores_TK
