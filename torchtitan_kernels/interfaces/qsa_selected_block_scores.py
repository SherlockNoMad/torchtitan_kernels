# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""QSA indexer scores of the selected blocks; -inf marks unused slots.

``scores_QG = sum_h relu(query_QHK @ key_GK.T) * scale``, then
``scores_QB = scores_QG.gather(-1, blocks_QB.clamp_min(0))`` with -inf where
``blocks_QB < 0``.

Copies torchtitan's ``indexer_scores`` local_compile region in Qwen3.8 Flash
Next (``torchtitan.models.qwen3_8_flash_next.attention._selected_block_scores``):
for one query chunk, the Qwen Sparse Attention indexer's differentiable scores
of the complete blocks each query selected, the student of the indexer KL
(``qsa_block_kl``). One dense Q x G GEMM, then a gather. Qwen4 reuses the
Flash-Next modules and so runs it too.

Dims: Q queries of the chunk (dynamic, at most the indexer's ``chunk_size``,
1024), H indexer heads, K indexer head dim, G candidate blocks (dynamic: the
microbatch's complete blocks, or the chunk's window of them, 1280 at 4K
context), B selected blocks per query: ``min(token_budget // compress_ratio,
num complete blocks)``. ``MODEL_DIMS`` lists each flavor's ``token_budget //
compress_ratio``; B is smaller only for a microbatch of fewer than
``token_budget`` tokens.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: native's einsum (the same cuBLAS GEMM), then hand-written
      Triton kernels (``kernels/triton/qsa_selected_block_scores``) for the
      ReLU, the head sum in the order of ATen's sum, the scale, gather and
      mask, and their backward into the einsum's; autograd runs native's
      einsum backward. Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take (see ``kernels.covers``) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.qsa_selected_block_scores import (
    covers as _triton_covers,
    qsa_selected_block_scores as _triton_qsa_selected_block_scores,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B": {"H": 4, "K": 128, "B": 512},
    "Qwen4 35B-A3B": {"H": 4, "K": 128, "B": 512},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    # The gather's backward scatter-adds only into distinct blocks (the -1
    # slots all add exact zeros), so it is deterministic. It is per query in
    # math (the block keys are shared, like a weight), but eager's fp32 GEMMs
    # pick their kernel by the query count, so a query's scores and gradient
    # change with the chunk size: not batch invariant.
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above; native's GEMM, so not batch invariant.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record,
# verification/records/qsa_selected_block_scores.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _forward_kernel (forward at Qwen3.8
    # Flash Next 125B-A6B @ 129 tokens): ptxv can't check it: error: Error: sass 0x0550:
    # FFMA2 operand R16.F32x2.HI_LO.NP not modeled `FADD2 R16, -R16.F32x2.HI_LO.NP,
    # RZ.F32`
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


def native_qsa_selected_block_scores(
    query_QHK: torch.Tensor,
    key_GK: torch.Tensor,
    blocks_QB: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    scores_QHG = torch.einsum("qhk,gk->qhg", query_QHK, key_GK)
    scores_QG = scores_QHG.relu().sum(1) * scale
    return scores_QG.gather(-1, blocks_QB.clamp_min(0)).masked_fill(
        blocks_QB < 0, -torch.inf
    )


def qsa_selected_block_scores(
    query_QHK: torch.Tensor,
    key_GK: torch.Tensor,
    blocks_QB: torch.Tensor,
    *,
    scale: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Head-summed ReLU indexer logits of each query's selected blocks.

    Args:
        query_QHK: The indexer queries, ``[Q, H, K]`` fp32.
        key_GK: The pooled, normalized block keys, ``[G, K]`` fp32.
        blocks_QB: Each query's selected blocks, ``[Q, B]`` int64, ascending
            distinct ids in ``[0, G)`` followed by -1.
        scale: The score scale, ``1 / sqrt(K)``.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The scores, ``[Q, B]`` fp32, -inf in unused slots, forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_qsa_selected_block_scores(
            query_QHK, key_GK, blocks_QB, scale=scale
        )
    _NUMERICS[backend].check()
    if not _triton_covers(query_QHK, key_GK, blocks_QB, scale=scale):
        # Inputs the kernels don't take: native, which is bitwise with itself.
        return native_qsa_selected_block_scores(
            query_QHK, key_GK, blocks_QB, scale=scale
        )
    return _triton_qsa_selected_block_scores(query_QHK, key_GK, blocks_QB, scale=scale)
