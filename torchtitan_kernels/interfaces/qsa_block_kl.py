# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""QSA indexer distillation loss: summed KL(teacher || indexer) over selected blocks.

With ``valid_QB = scores_QB != -inf``: ``log_q_QB = log_softmax(scores_QB)``
(unused slots at the fp32 minimum), ``t_QB = teacher_QB * valid_QB``
L1-normalized per query (clamped at 1e-30), and
``kl = sum xlogy(t_QB, t_QB) - t_QB * log_q_QB``.

Copies torchtitan's ``indexer_loss`` local_compile region in Qwen3.8 Flash Next
(``torchtitan.models.qwen3_8_flash_next.attention.QSAIndexerLoss.block_kl``):
the Qwen Sparse Attention indexer's KL to the main attention's block weights.
``scores_QB`` are the indexer's selected-block scores
(``qsa_selected_block_scores``) and the only input that takes a gradient;
``teacher_QB`` is the head-mean attention probability max-pooled per block.
Qwen4 reuses the Flash-Next modules and so runs it too.

Dims: Q tokens (dynamic), B selected blocks per token: ``min(token_budget //
compress_ratio, num complete blocks)``. ``MODEL_DIMS`` lists each flavor's
``token_budget // compress_ratio``; B is smaller only for a microbatch of fewer
than ``token_budget`` tokens.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/qsa_block_kl``)
      that add each row's sums in the order of native's softmax kernels and
      generic reduction and sum the loss in the order of native's sum, for B
      in 256, 512 and 1024. Bitwise with native on GB300 (sm_103) with torch
      2.17.0.dev20261215+cu132 and Triton 3.9.0; other builds or GPUs can
      change native's order. Nothing checks the target at run time. Inputs
      the kernels don't take (a microbatch's smaller B) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.qsa_block_kl import (
    covers as _triton_covers,
    qsa_block_kl as _triton_qsa_block_kl,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B": {"B": 512},
    "Qwen4 35B-A3B": {"B": 512},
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
# keeps it equal to the op's record, verification/records/qsa_block_kl.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _forward_kernel (forward at Qwen3.8
    # Flash Next 125B-A6B @ 129 tokens): ptxv can't check it: error: Error: sass 0x6880:
    # FFMA2 operand R70.F32x2.LO_HI.NP not modeled `FADD2 R56, -R70.F32x2.LO_HI.NP,
    # R56.F32x2.HI_LO`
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


def native_qsa_block_kl(
    scores_QB: torch.Tensor, teacher_QB: torch.Tensor
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    # -inf marks unused slots; a NaN score propagates instead of dropping out.
    valid_QB = scores_QB != -torch.inf
    log_probs_QB = torch.nn.functional.log_softmax(
        scores_QB.masked_fill(~valid_QB, torch.finfo(torch.float32).min), -1
    )
    teacher_QB = teacher_QB.detach() * valid_QB
    teacher_QB = teacher_QB / teacher_QB.sum(-1, keepdim=True).clamp_min(1e-30)
    return (torch.xlogy(teacher_QB, teacher_QB) - teacher_QB * log_probs_QB).sum()


def qsa_block_kl(
    scores_QB: torch.Tensor,
    teacher_QB: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """KL divergence of the indexer from the teacher, summed over selected blocks.

    Args:
        scores_QB: The indexer scores, ``[Q, B]`` fp32, -inf in unused slots.
        teacher_QB: The teacher block weights, ``[Q, B]`` fp32, no gradient.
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
        return native_qsa_block_kl(scores_QB, teacher_QB)
    _NUMERICS[backend].check()
    if not _triton_covers(scores_QB, teacher_QB):
        # Inputs the kernels don't take, such as a microbatch's smaller B:
        # native, which is bitwise with itself.
        return native_qsa_block_kl(scores_QB, teacher_QB)
    return _triton_qsa_block_kl(scores_QB, teacher_QB)
