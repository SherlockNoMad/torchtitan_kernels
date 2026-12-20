# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mask the routes of padding tokens: expert id -1, score 0.

Copies torchtitan's ``dist_moe_padded_route_mask`` local_compile region
(``torchtitan.models.common.dist_moe.routed_experts._mask_padded_routes``).
Dist-MoE is a config transform, so any MoE model whose experts it accepts can
run the op.

Dims: T tokens (dynamic), K experts per token (top-k). ``MODEL_DIMS`` lists the
fixed dims of each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: a hand-written Triton kernel each way
      (``kernels/triton/mask_padded_routes``): the forward writes both outputs
      in one pass. Copies and fills bits as native does, so bitwise with it.
      Inputs the kernels don't take (see ``kernels.covers``) raise
      ``ValueError``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.mask_padded_routes import (
    mask_padded_routes as _triton_mask_padded_routes,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1). DeepSeek V4 and GPT-OSS are
# absent: Dist-MoE rejects their experts (LimitedSwiGLU; non-stock projections).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek V3 16B": {"K": 6},
    "DeepSeek V3 236B": {"K": 6},
    "DeepSeek V3 671B": {"K": 8},
    "Inkling 2 2-small": {"K": 8},
    "Kimi K2.7 moonlight-16B-A3B": {"K": 6},
    "Kimi K2.7 Kimi-VL-A3B": {"K": 6},
    "Kimi K2.7 Kimi-K2.5": {"K": 8},
    "Kimi K3 Kimi-K3": {"K": 16},
    "Kimi K3.1 Kimi-K3.1-Pro": {"K": 16},
    "Muse Spark 816B-A42B": {"K": 8},
    "Qwen3 30B-A3B": {"K": 8},
    "Qwen3 235B-A22B": {"K": 8},
    "Qwen3.5 35B-A3B": {"K": 8},
    "Qwen3.5 122B-A10B": {"K": 8},
    "Qwen3.5 397B-A17B": {"K": 10},
    "Qwen3.6 35B-A3B": {"K": 8},
    "Qwen3.8 2.4T-A95B": {"K": 10},
    "Qwen3.8 Flash Next 125B-A6B": {"K": 10},
    "Qwen4-MoE 35B-A3B": {"K": 8},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/mask_padded_routes.json.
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
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(ids, scores)``, masked; the scores' gradient is masked the same
        way. The numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_mask_padded_routes(
            topk_expert_ids_TK, topk_scores_TK, padding_mask_T
        )
    _NUMERICS[backend].check()
    return _triton_mask_padded_routes(
        topk_expert_ids_TK, topk_scores_TK, padding_mask_T
    )
