# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-entropy loss: ``sum_t (logsumexp(pred_TV[t]) - pred_TV[t, labels_T[t]])``.

Copies torchtitan's ``loss`` local_compile region
(``torchtitan.components.loss.cross_entropy_loss``) at TP 1: the cross-entropy
of the fp32-upcast logits over the tokens whose label isn't ``IGNORE_INDEX``,
summed (``reduction="sum"``, the default, which every language model's
``CrossEntropyLoss`` runs on the LM head's logits, per chunk under
``ChunkedLossWrapper``) or per token (``reduction="none"``, native only). At
TP > 1 torchtitan computes it vocab-parallel over each rank's vocab shard
instead; a shard raises here, on every backend.

Dims: T tokens (dynamic), V vocabulary size. ``MODEL_DIMS`` lists one flavor
per distinct production vocabulary size.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
    - TRITON: hand-written Triton kernels (``kernels/triton/cross_entropy_loss``)
      that add each row's softmax sum in the order of native's log_softmax
      and sum the loss with native's nll_loss. Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0; other
      builds or GPUs can change native's order. Nothing checks the target at
      run time. Inputs the kernels don't take (V < 16384, fp16 logits) raise
      ``ValueError``.
"""

import enum
from typing import Literal

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.triton.cross_entropy_loss import (
    cross_entropy_loss as _triton_cross_entropy_loss,
)

# Labels the loss skips: PyTorch's default ignore index, as in torchtitan.
IGNORE_INDEX = -100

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


def native_cross_entropy_loss(
    pred_TV: torch.Tensor,
    labels_T: torch.Tensor,
    *,
    reduction: Literal["sum", "none"] = "sum",
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region at TP 1."""
    return torch.nn.functional.cross_entropy(
        pred_TV.float(), labels_T, reduction=reduction, ignore_index=IGNORE_INDEX
    )


def cross_entropy_loss(
    pred_TV: torch.Tensor,
    labels_T: torch.Tensor,
    *,
    global_vocab_size: int | None = None,
    reduction: Literal["sum", "none"] = "sum",
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """Cross-entropy of the fp32-upcast logits over the labeled tokens.

    Args:
        pred_TV: The logits, ``[T, V]`` (bf16, or fp32 for models whose LM head
            returns fp32), over the whole vocabulary.
        labels_T: The target ids, ``[T]`` int64; ``IGNORE_INDEX`` skips a token.
        global_vocab_size: The vocabulary size torchtitan passes, V or None.
            Another value means ``pred_TV`` is a TP rank's vocab shard, which
            no backend supports.
        reduction: ``"sum"`` over the labeled tokens, or ``"none"`` for each
            token's loss (native only).
        backend: ``"native"`` or ``"triton"``.

    Returns:
        The summed cross-entropy, a fp32 scalar, or with ``reduction="none"``
        each token's, ``[T]`` fp32 (0 for a skipped token); forward and
        backward, with the numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), inputs it doesn't support, a
            vocab shard, or a reduction the backend doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if reduction not in ("sum", "none"):
        raise ValueError(f"Unsupported cross-entropy reduction: {reduction!r}")
    if global_vocab_size not in (None, pred_TV.shape[-1]):
        raise ValueError(
            "vocab-parallel cross-entropy isn't supported: pred_TV's V = "
            f"{pred_TV.shape[-1]} is not global_vocab_size = {global_vocab_size} "
            "(a TP > 1 vocab shard)"
        )
    if backend == Backend.NATIVE.value:
        return native_cross_entropy_loss(pred_TV, labels_T, reduction=reduction)
    _NUMERICS[backend].check()
    if reduction != "sum":
        raise ValueError(
            f'triton cross_entropy_loss takes reduction="sum" only, got {reduction!r}'
        )
    return _triton_cross_entropy_loss(pred_TV, labels_T, ignore_index=IGNORE_INDEX)
