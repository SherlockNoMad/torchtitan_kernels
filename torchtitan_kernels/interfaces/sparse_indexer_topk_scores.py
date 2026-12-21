# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sparse indexer top-k scores: ``sum_h relu(idx_q[t, h] . idx_k[gather[t, k]]) * idx_w[t, h]``.

``-inf`` where ``topk_indices[t, k] < 0``.

Copies torchtitan's ``sparse_indexer_topk_scores`` kernel override point
(``torchtitan.models.deepseek_v4.compressor._sparse_indexer_topk_scores``,
called by ``InnerIndexer`` when the indexer loss needs scores): the lightning
indexer's differentiable scores of each token's selected compressed keys, the
student of ``SparseIndexerLoss``. Kimi K3.1's sparse attention reuses
DeepSeek-V4's ``InnerIndexer`` and so runs it too.

Native gathers each slot's key row with ``F.embedding`` (a padding slot reads
row ``t % S``, so its zero gradient lands on no single hot row), takes the
q . k logits with one bf16 einsum (a batched GEMM, float32 accumulation
rounded to bf16), then runs the ``sparse_indexer_scores`` region
(``interfaces/sparse_indexer_scores.py``): relu, the product with ``idx_w``
rounded to bf16, the head sum in float32 rounded once, -inf in padding
slots. Backward: the region's, the einsum's (two batched GEMMs, bf16 out)
and ``F.embedding``'s, which sums each key row's slot gradients (the einsum
backward's bf16 outputs) in float32 and rounds once.

Dims: T tokens (dynamic; context parallelism shards them), H indexer heads,
D indexer head dim, S compressed-pool rows (dynamic: about T / R for a
compress ratio R), K selected slots per token: ``min(index_topk, max_k //
R)``, where ``max_k`` is the attention metadata's maximum document length.
``MODEL_DIMS`` lists each flavor's ``index_topk`` and R; K is smaller when
``max_k < index_topk * R``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
"""

import enum

import torch
import torch.nn.functional as F

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.sparse_indexer_scores import (
    native_sparse_indexer_scores,
)

# Its @kernel_override point is declared by SherlockNoMad/torchtitan#35,
# not yet in upstream torchtitan (see README.md).
IN_UPSTREAM_TORCHTITAN = False

# Fixed dims per model flavor (Kimi-K3.1-Pro_mm runs Kimi-K3.1-Pro's).
# InnerIndexer's inputs are replicated across tensor parallelism (heads
# aren't sharded), so every TP degree runs these. R is the compress ratio:
# about T / R compressed-pool rows.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"H": 64, "D": 128, "K": 512, "R": 4},
    "DeepSeek-V4 deepseek_v4_pro": {"H": 64, "D": 128, "K": 1024, "R": 4},
    "Kimi K3.1 Kimi-K3.1-Pro": {"H": 32, "D": 128, "K": 2048, "R": 1},
}


class Backend(enum.Enum):
    NATIVE = "native"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    # F.embedding's backward sorts the slots by key row and sums each row's in
    # a fixed order, except for a pool under 4 rows per SM with over 30 slots
    # per row, where it adds partial sums with float32 atomics (unless
    # deterministic algorithms are on): not deterministic. Batch variant: the
    # logits and the query gradient are cuBLAS batched GEMMs, which don't
    # promise a batch's bits across batch counts.
    Backend.NATIVE.value: Numerics(
        is_deterministic=False, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_sparse_indexer_topk_scores(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    idx_w: torch.Tensor,
    topk_indices: torch.Tensor,
    gather_indices_TK: torch.Tensor,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's function."""
    valid_TK = topk_indices >= 0
    row_ids_T1 = (
        torch.arange(
            topk_indices.size(0),
            device=topk_indices.device,
            dtype=gather_indices_TK.dtype,
        )
        % max(idx_k.size(0), 1)
    ).unsqueeze(-1)
    gather_indices_TK = torch.where(valid_TK, gather_indices_TK, row_ids_T1)
    selected_TKD = F.embedding(gather_indices_TK, idx_k)
    logits_THK = torch.einsum("thd,tkd->thk", idx_q, selected_TKD)
    return native_sparse_indexer_scores(logits_THK, idx_w, valid_TK)


def sparse_indexer_topk_scores(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    idx_w: torch.Tensor,
    topk_indices: torch.Tensor,
    gather_indices_TK: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Indexer scores of the selected compressed keys, differentiable.

    Args:
        idx_q: The rotated indexer queries, ``[T, H, D]`` bf16.
        idx_k: The rotated compressed keys, ``[S, D]`` bf16.
        idx_w: The scaled per-head weights, ``[T, H]`` bf16.
        topk_indices: The selections, ``[T, K]`` int32, -1 in unusable slots.
        gather_indices_TK: Each selection's row of ``idx_k``, ``[T, K]``
            int32 (0 in unusable slots).
        backend: ``"native"``.

    Returns:
        The scores, ``[T, K]`` bf16, -inf in unusable slots, forward and
        backward (gradients for ``idx_q``, ``idx_k`` and ``idx_w``), with the
        numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    return native_sparse_indexer_topk_scores(
        idx_q, idx_k, idx_w, topk_indices, gather_indices_TK
    )
