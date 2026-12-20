# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sparse indexer teacher: head-averaged attention weights of the selected slots.

``p_TK = sum_h exp(logits_THK * softmax_scale - attn_lse_TH[:, :, None])
/ num_heads``, with invalid slots contributing 0.

Copies torchtitan's ``indexer_teacher`` local_compile region in DeepSeek-V4
(``torchtitan.models.deepseek_v4.compressor._sparse_indexer_teacher_chunk``):
one query chunk of ``SparseIndexerLoss``'s distillation target, the main
attention's probability of each selected compressed-KV slot (normalized by the
main kernel's LSE, which also covers the window and the sink), averaged over
heads. It runs without gradient. Kimi K3.1's sparse attention reuses
DeepSeek-V4's ``SparseIndexerLoss`` and so runs it too.

Dims: T tokens of the query chunk (dynamic, at most the loss's ``chunk_size``,
128 by default), H attention heads, K selected slots per token:
``min(index_topk, max_k // compress_ratio)``, where ``max_k`` is the attention
metadata's maximum document length (the context length when the metadata is
static, else the microbatch's longest document). ``MODEL_DIMS`` lists each
flavor's ``index_topk``; K is smaller when ``max_k < index_topk *
compress_ratio``.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: a hand-written Triton kernel (``kernels/triton/sparse_indexer_teacher``)
      that adds the heads in the order of ATen's strided sum and rounds
      everything else where native's kernels do. Bitwise with native on
      GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Inputs the kernel doesn't take (K % 4 != 0,
      T x K < 128, more than 256 heads, other dtypes or layouts, inputs that
      require grad) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.sparse_indexer_teacher import (
    sparse_indexer_teacher as _triton_sparse_indexer_teacher,
)
from torchtitan_kernels.kernels.triton.sparse_indexer_teacher.kernels import (
    covers as _triton_covers,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "DeepSeek-V4 deepseek_v4_flash": {"H": 64, "K": 512},
    "DeepSeek-V4 deepseek_v4_pro": {"H": 128, "K": 1024},
    "Kimi K3.1 Kimi-K3.1-Pro": {"H": 96, "K": 2048},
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
# keeps it equal to the op's record, verification/records/sparse_indexer_teacher.json.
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


def native_sparse_indexer_teacher(
    logits_THK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    *,
    softmax_scale: float,
    num_heads: int,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    logits_THK = logits_THK * softmax_scale - attn_lse_TH[:, :, None].float()
    logits_THK = logits_THK.masked_fill(~valid_TK[:, None], -torch.inf)
    return logits_THK.exp().sum(dim=1) / num_heads


def sparse_indexer_teacher(
    logits_THK: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    valid_TK: torch.Tensor,
    *,
    softmax_scale: float,
    num_heads: int,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Head-averaged main-attention probability of each selected slot.

    Args:
        logits_THK: The unscaled query-key logits of the selected slots,
            ``[T, H, K]`` fp32.
        attn_lse_TH: The main attention's log-sum-exp, ``[T, H]`` fp32 (a
            transposed view of the kernel's ``[H, T]`` output).
        valid_TK: True for a usable, non-padding slot, ``[T, K]`` bool.
        softmax_scale: The main attention's softmax scale.
        num_heads: The number of attention heads over all TP ranks.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The target weights, ``[T, K]`` fp32, 0 in unusable slots, with the
        numerics ``get_numerics(backend)`` declares (it takes no gradient).

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    args = (logits_THK, attn_lse_TH, valid_TK)
    scalars = dict(softmax_scale=softmax_scale, num_heads=num_heads)
    if backend == Backend.NATIVE.value:
        return native_sparse_indexer_teacher(*args, **scalars)
    _NUMERICS[backend].check()
    if not _triton_covers(*args, num_heads=num_heads):
        # Inputs the kernel doesn't take: native, which is bitwise with
        # itself.
        return native_sparse_indexer_teacher(*args, **scalars)
    return _triton_sparse_indexer_teacher(*args, **scalars)
