# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Summed cross-entropy and per-token logsumexp, sharing one logsumexp.

``lse_T = where(valid_T, logsumexp(pred_TV.float(), -1), 0)`` and
``ce = sum_t where(valid_T, lse - pred_TV.float()[t, labels_T[t]], 0)``, with
``valid_T = labels_T != IGNORE_INDEX``.

Copies torchtitan's ``loss`` local_compile region
(``torchtitan.components.loss.cross_entropy_and_logsumexp``) at TP 1.
``CrossEntropyLoss`` runs it instead of ``cross_entropy_loss`` when z-loss is
on (``z_loss_weight``), which any language model flavor can enable; the z-loss
is ``sum(lse_T ** 2)``.

Dims: T tokens (dynamic), V vocabulary size. ``MODEL_DIMS`` lists one flavor
per distinct production vocabulary size.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels
      (``kernels/triton/cross_entropy_and_logsumexp``) that add logsumexp's
      sum in the order of native's generic reduction and the backward's
      softmax sum in the order of native's softmax. Bitwise with native on
      GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and Triton
      3.9.0; other builds or GPUs can change native's order, and how native
      splits logsumexp's sum depends on the SM count and threads per SM.
      Nothing checks the target at run time. Inputs the kernels don't take
      (V outside [16384, 262144], fp16 logits) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.cross_entropy_and_logsumexp import (
    covers as _triton_covers,
    cross_entropy_and_logsumexp as _triton_cross_entropy_and_logsumexp,
)

# Labels the loss skips: PyTorch's default ignore index, as in torchtitan.
IGNORE_INDEX = -100

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1): one flavor per distinct vocab.
MODEL_DIMS: dict[str, dict[str, int]] = {
    # Also Llama 3 1B, 3B, 70B and 405B.
    "Llama 3 8B": {"V": 128256},
    # Also every Qwen3 dense and MoE flavor.
    "Qwen3 32B": {"V": 151936},
    # Also Qwen3.5, Qwen3.6, Qwen3.8, Qwen3.8 Flash Next and Qwen4.
    "Qwen3.5 397B-A17B": {"V": 248320},
    # Also DeepSeek-V3 236B.
    "DeepSeek-V3 16B": {"V": 102400},
    # Also DeepSeek-V4 deepseek_v4_flash and deepseek_v4_pro.
    "DeepSeek-V3 671B": {"V": 129280},
    # Also GPT-OSS 20b.
    "GPT-OSS 120b": {"V": 201088},
    # Also Kimi K2.7 (moonlight-16B-A3B, Kimi-VL-A3B, Kimi-K2.5) and Kimi K3.
    "Kimi K3.1 Kimi-K3.1-Pro": {"V": 163840},
    # Both heads return fp32 logits.
    "Muse Glimmer 30B": {"V": 202048},
    "Muse Spark 816B-A42B": {"V": 202048},
    # The LM head's output vocabulary. fp32 (soft-capped) logits.
    "Inkling2 2-small": {"V": 200058},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    # The cross-entropy sums over tokens, so it is not batch invariant.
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
# keeps it equal to the op's record,
# verification/records/cross_entropy_and_logsumexp.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First:
    # _ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_14func_wrapper_tIfZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEjfLi4ELi4EEEEEvT1_
    # (forward at DeepSeek-V3 16B @ 17 tokens): fault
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


def native_cross_entropy_and_logsumexp(
    pred_TV: torch.Tensor, labels_T: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    logits_TV = pred_TV.float()
    valid_T = labels_T != IGNORE_INDEX
    lse_T = torch.logsumexp(logits_TV, dim=-1)
    target_T = logits_TV.gather(
        -1, torch.where(valid_T, labels_T, 0).unsqueeze(-1)
    ).squeeze(-1)
    return torch.where(valid_T, lse_T - target_T, 0).sum(), torch.where(
        valid_T, lse_T, 0
    )


def cross_entropy_and_logsumexp(
    pred_TV: torch.Tensor,
    labels_T: torch.Tensor,
    *,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed cross-entropy and per-token logsumexp of the fp32-upcast logits.

    Args:
        pred_TV: The logits, ``[T, V]`` (bf16, or fp32 for models whose LM head
            returns fp32).
        labels_T: The target ids, ``[T]`` int64; ``IGNORE_INDEX`` skips a token.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(ce, lse_T)``: the cross-entropy summed over labeled tokens, a fp32
        scalar, and the logsumexp of each token's logits, ``[T]`` fp32, 0 for
        ignored tokens; forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_cross_entropy_and_logsumexp(pred_TV, labels_T)
    _NUMERICS[backend].check()
    if not _triton_covers(pred_TV, labels_T):
        # Inputs the kernels don't take (no model's): native, which is
        # bitwise with itself.
        return native_cross_entropy_and_logsumexp(pred_TV, labels_T)
    return _triton_cross_entropy_and_logsumexp(
        pred_TV, labels_T, ignore_index=IGNORE_INDEX
    )
