# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sparse indexer distillation loss: summed KL(teacher || indexer) over valid slots.

``log_q_TK = log_softmax(logits_TK)`` over each token's valid slots (a token
with none gets a uniform row, then masked out), ``w_TK = p_TK if mass_weighted
else t_TK``, and ``kl = sum_{t, k valid} xlogy(w_TK, t_TK) - w_TK * log_q_TK``.

Copies torchtitan's ``indexer_loss`` local_compile region in DeepSeek-V4
(``torchtitan.models.deepseek_v4.compressor.SparseIndexerLoss._logged_kl``):
``p_TK`` is the head-averaged teacher (``sparse_indexer_teacher``), ``t_TK`` its
L1 normalization, ``logits_TK`` the fp32 indexer scores
(``sparse_indexer_scores``) and the only input that takes a gradient.
``mass_weighted`` weights each token's KL by its compressed attention mass
(``SparseIndexerLoss.Config.mass_weighted``, off by default). Kimi K3.1's sparse
attention reuses DeepSeek-V4's ``SparseIndexerLoss`` and so runs it too.

Dims: T tokens (dynamic), K selected slots per token:
``min(index_topk, max_k // compress_ratio)``, where ``max_k`` is the attention
metadata's maximum document length (the context length when the metadata is
static, else the microbatch's longest document). ``MODEL_DIMS`` lists each
flavor's ``index_topk``; K is smaller when ``max_k < index_topk *
compress_ratio``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/sparse_indexer_kl``)
      that add each row's log_softmax sums in the order of native's softmax
      kernels and the loss in the order of native's sum, for K in 512, 1024
      and 2048. Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take (a microbatch's smaller K) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.sparse_indexer_kl import (
    covers as _triton_covers,
    sparse_indexer_kl as _triton_sparse_indexer_kl,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"K": 512},
    "DeepSeek-V4 deepseek_v4_pro": {"K": 1024},
    "Kimi K3.1 Kimi-K3.1-Pro": {"K": 2048},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    # The loss sums over tokens, so it is not batch invariant.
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
# keeps it equal to the op's record, verification/records/sparse_indexer_kl.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _cta_sum_kernel (forward at
    # DeepSeek-V4 deepseek_v4_pro @ 129 tokens): inconclusive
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


def native_sparse_indexer_kl(
    p_TK: torch.Tensor,
    t_TK: torch.Tensor,
    logits_TK: torch.Tensor,
    slot_valid_TK: torch.Tensor,
    *,
    mass_weighted: bool,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    log_student_TK = torch.nn.functional.log_softmax(
        logits_TK.masked_fill(~slot_valid_TK, -torch.inf).masked_fill(
            ~slot_valid_TK.any(dim=-1, keepdim=True), 0.0
        ),
        dim=-1,
    )

    weight_TK = p_TK if mass_weighted else t_TK
    log_student_TK = log_student_TK.masked_fill(~slot_valid_TK, 0.0)
    weighted_TK = torch.special.xlogy(weight_TK, t_TK) - weight_TK * log_student_TK
    return weighted_TK.masked_fill(~slot_valid_TK, 0.0).sum()


def sparse_indexer_kl(
    p_TK: torch.Tensor,
    t_TK: torch.Tensor,
    logits_TK: torch.Tensor,
    slot_valid_TK: torch.Tensor,
    *,
    mass_weighted: bool,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """KL divergence of the indexer from the teacher, summed over valid slots.

    Args:
        p_TK: The head-averaged teacher weights, ``[T, K]`` fp32, no gradient.
        t_TK: ``p_TK`` L1-normalized per token, ``[T, K]`` fp32, no gradient.
        logits_TK: The indexer scores, ``[T, K]`` fp32, -inf in unusable slots.
        slot_valid_TK: True for a usable, non-padding slot, ``[T, K]`` bool.
        mass_weighted: Weight the KL by ``p_TK`` instead of ``t_TK``.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The summed KL, a fp32 scalar, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_sparse_indexer_kl(
            p_TK, t_TK, logits_TK, slot_valid_TK, mass_weighted=mass_weighted
        )
    _NUMERICS[backend].check()
    if not _triton_covers(p_TK, t_TK, logits_TK, slot_valid_TK):
        # Inputs the kernels don't take, such as a microbatch's smaller K:
        # native, which is bitwise with itself.
        return native_sparse_indexer_kl(
            p_TK, t_TK, logits_TK, slot_valid_TK, mass_weighted=mass_weighted
        )
    return _triton_sparse_indexer_kl(
        p_TK, t_TK, logits_TK, slot_valid_TK, mass_weighted=mass_weighted
    )
