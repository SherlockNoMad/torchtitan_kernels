# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sparse indexer scores: ``sum_h relu(logits_THK) * idx_w_TH``, -inf where invalid.

``scores_TK = (relu(logits_THK) * idx_w_TH[:, :, None]).sum(1)``, then
``masked_fill(~valid_TK, -inf)``.

Copies torchtitan's ``sparse_indexer_scores`` local_compile region in
DeepSeek-V4 (``torchtitan.models.deepseek_v4.compressor._weighted_relu_scores``):
the lightning indexer's differentiable scores of each token's selected
compressed-KV slots, the student of ``SparseIndexerLoss``. Kimi K3.1's sparse
attention reuses DeepSeek-V4's ``InnerIndexer`` and so runs it too.

Dims: T tokens (dynamic), H indexer heads, K selected slots per token:
``min(index_topk, max_k // compress_ratio)``, where ``max_k`` is the attention
metadata's maximum document length (the context length when the metadata is
static, else the microbatch's longest document). ``MODEL_DIMS`` lists each
flavor's ``index_topk``; K is smaller when ``max_k < index_topk *
compress_ratio``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/sparse_indexer_scores``)
      that sum over the heads (forward) and over the slots (the weights'
      gradient) in the order of native's ATen reductions, for the models'
      (H, K). Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take (a microbatch's smaller K) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.sparse_indexer_scores import (
    covers as _triton_covers,
    sparse_indexer_scores as _triton_sparse_indexer_scores,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"H": 64, "K": 512},
    "DeepSeek-V4 deepseek_v4_pro": {"H": 64, "K": 1024},
    "Kimi K3.1 Kimi-K3.1-Pro": {"H": 32, "K": 2048},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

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
# keeps it equal to the op's record, verification/records/sparse_indexer_scores.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _backward_kernel (backward at
    # DeepSeek-V4 deepseek_v4_flash @ 1 tokens): ptxv can't check it: error: Error: sass
    # 0x2470: FFMA2 operand R90.F32x2.HI_LO.NP not modeled `FADD2 R88,
    # R90.F32x2.HI_LO.NP, R88.F32x2.HI_LO.NP`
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


def native_sparse_indexer_scores(
    logits_THK: torch.Tensor, idx_w_TH: torch.Tensor, valid_TK: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    scores_TK = (logits_THK.relu() * idx_w_TH.unsqueeze(-1)).sum(dim=1)
    return scores_TK.masked_fill(~valid_TK, -torch.inf)


def sparse_indexer_scores(
    logits_THK: torch.Tensor,
    idx_w_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Head-weighted sum of the ReLU'd indexer logits of each selected slot.

    Args:
        logits_THK: The indexer query-key logits of the selected slots,
            ``[T, H, K]`` bf16.
        idx_w_TH: The per-head indexer weights, ``[T, H]`` bf16.
        valid_TK: True for a usable slot, ``[T, K]`` bool.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The scores, ``[T, K]`` in the logits' dtype, -inf in unusable slots,
        forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_sparse_indexer_scores(logits_THK, idx_w_TH, valid_TK)
    _NUMERICS[backend].check()
    if not _triton_covers(logits_THK, idx_w_TH, valid_TK):
        # Inputs the kernels don't take, such as a microbatch's smaller K:
        # native, which is bitwise with itself.
        return native_sparse_indexer_scores(logits_THK, idx_w_TH, valid_TK)
    return _triton_sparse_indexer_scores(logits_THK, idx_w_TH, valid_TK)
