# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MoE router expert selection: each token's top-k experts by biased score.

Copies torchtitan's ``moe_router_topk`` kernel override point
(``torchtitan.models.common.moe.moe._topk_experts``), which
``TokenChoiceTopKRouter._select_experts`` runs: ``torch.topk(s_TE, K,
sorted=False)`` with ``s_TE = scores_TE + expert_bias_E`` (``scores_TE`` alone
without a bias). DeepSeek V3's router runs it when the flavor sets no expert
groups, DeepSeek V4's on its layers without hash routing; the round-robin and
quantile-balanced routers (Kimi K3, Kimi K3.1) don't.

On CUDA ``torch.topk(sorted=False)`` breaks ties at the k-th value toward the
smaller index and returns the ids above the k-th value in ascending order,
then the ids equal to it. The MoE combine sums a token's routes in this column
order, so another order of the same experts changes its rounding.

Dims: T tokens (dynamic), E routed experts, K experts per token. Neither
shards: the router runs on each rank's tokens. ``MODEL_DIMS`` lists the fixed
dims of each model that runs the op, ``EXPERT_BIAS_MODELS`` those that pass
the load-balancing bias.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: a hand-written Triton kernel (``kernels/triton/moe_router_topk``):
      the bias add and the selection in one pass over the scores, ordering
      values as ATen's CUDA topk does. Bitwise with native on GB300 (sm_103)
      with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or
      GPUs can change native's order. Nothing checks the target at run time.
      Inputs the kernel doesn't take raise ``ValueError``. Default: a kernel
      override calls the op without ``backend``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.moe_router_topk import (
    moe_router_topk as _triton_moe_router_topk,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#31,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor. The router scores in float32. A multimodal
# flavor's MoE layers have its text flavor's dims.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek V3 16B": {"E": 64, "K": 6},
    "DeepSeek V4 deepseek_v4_flash": {"E": 256, "K": 6},
    "DeepSeek V4 deepseek_v4_pro": {"E": 384, "K": 6},
    "gpt-oss 20b": {"E": 32, "K": 4},
    "gpt-oss 120b": {"E": 128, "K": 4},
    "Inkling 2 2-small": {"E": 384, "K": 8},
    "Inkling 2 2-mini": {"E": 128, "K": 8},
    "Kimi K2.7 moonlight-16B-A3B": {"E": 64, "K": 6},
    "Kimi K2.7 Kimi-VL-A3B": {"E": 64, "K": 6},
    "Kimi K2.7 Kimi-K2.5": {"E": 384, "K": 8},
    "Muse Spark 816B-A42B": {"E": 256, "K": 8},
    "Qwen3 30B-A3B": {"E": 128, "K": 8},
    "Qwen3 235B-A22B": {"E": 128, "K": 8},
    "Qwen3.5 35B-A3B": {"E": 256, "K": 8},
    "Qwen3.5 122B-A10B": {"E": 256, "K": 8},
    "Qwen3.5 397B-A17B": {"E": 512, "K": 10},
    "Qwen3.6 35B-A3B": {"E": 256, "K": 8},
    "Qwen3.8 2.4T-A95B": {"E": 512, "K": 10},
    "Qwen3.8 Flash Next 125B-A6B": {"E": 512, "K": 10},
    "Qwen4-MoE 35B-A3B": {"E": 256, "K": 8},
}

# The flavors with a load-balancing expert bias, float32 ``[E]``.
EXPERT_BIAS_MODELS: frozenset[str] = frozenset(
    {
        "DeepSeek V3 16B",
        "DeepSeek V4 deepseek_v4_flash",
        "DeepSeek V4 deepseek_v4_pro",
        "Inkling 2 2-small",
        "Inkling 2 2-mini",
        "Kimi K2.7 moonlight-16B-A3B",
        "Kimi K2.7 Kimi-VL-A3B",
        "Kimi K2.7 Kimi-K2.5",
        "Muse Spark 816B-A42B",
    }
)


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
# keeps it equal to the op's record, verification/records/moe_router_topk.json.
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


def native_moe_router_topk(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    *,
    top_k: int,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    scores_for_choice_TE = (
        scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
    )
    return torch.topk(scores_for_choice_TE, k=top_k, dim=-1, sorted=False).indices


def moe_router_topk(
    scores_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    *,
    top_k: int,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Pick each token's top-k experts by biased score.

    Args:
        scores_TE: The router's scores, ``[T, E]`` float32.
        expert_bias_E: The load-balancing bias, ``[E]`` float32, or None.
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
    if backend == Backend.NATIVE.value:
        return native_moe_router_topk(scores_TE, expert_bias_E, top_k=top_k)
    _NUMERICS[backend].check()
    return _triton_moe_router_topk(scores_TE, expert_bias_E, top_k=top_k)
