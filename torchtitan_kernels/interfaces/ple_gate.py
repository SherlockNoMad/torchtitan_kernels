# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PLE gate: ``gated_TSD = sigmoid(ssqrt(score_TS)) * value_TD``, and its norm.

Copies torchtitan's ``ple_gate`` local_compile region in Qwen3.8 Flash Next
(``qwen3_8_flash_next.embedding.PLELayer.gate``), which Qwen4 reuses; the RL
generator's ``VLLMPLELayer._decode_gate(_decode_score(...))`` computes the
same. Per-layer embedding (PLE) gates a lexical value into each residual
stream::

    score_TS = sum_D(norm_key(key_TSD) * norm_query(x_TSD)) / sqrt(D)
    ssqrt(s) = sqrt(max(|s|, 1e-6)) * sign(s)
    gated_TC = (sigmoid(ssqrt(score_TS)) * value_TD), flattened over S, D
    normed_TC = norm_conv(gated_TC)

Each norm is a grouped offset RMSNorm: ``(1 + weight_C) * rms_norm(x_TSD)``,
normalized per stream (group of D) in fp32 and cast back to the input dtype.
torchtitan's ``PLELayer`` holds the three norms, all with the same eps; this
op takes their weights and the eps.

Dims: T tokens (dynamic), S residual streams, D model dim, C = S * D (the
streams side by side). ``MODEL_DIMS`` lists the fixed dims of each model that
runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/ple_gate``), for each model's S and D.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.ple_gate import (
    REGION as _INDUCTOR_TRITON_REGION,
)

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B-text": {"S": 4, "D": 2560},
    "Qwen4 35B-A3B": {"S": 4, "D": 2048},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    # Not batch invariant: the int64-indexed specializations (from 209,716
    # tokens at D = 2560, 262,145 at D = 2048) sum each token's rows in another
    # order than the int32 ones, so a token's results change when the batch
    # crosses that size.
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=False, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def _grouped_offset_rms_norm(
    x_TC: torch.Tensor, weight_C: torch.Tensor, *, group_size: int, eps: float
) -> torch.Tensor:
    """torchtitan's ``GroupedOffsetRMSNorm.forward``, the same ops."""
    x_TSD = x_TC.unflatten(-1, (-1, group_size)).float()
    normed_TSD = torch.nn.functional.rms_norm(x_TSD, (group_size,), None, eps)
    return (normed_TSD.flatten(-2) * (1 + weight_C.float())).to(x_TC.dtype)


def native_ple_gate(
    key_TC: torch.Tensor,
    x_TC: torch.Tensor,
    value_TD: torch.Tensor,
    norm_key_weight_C: torch.Tensor,
    norm_query_weight_C: torch.Tensor,
    norm_conv_weight_C: torch.Tensor,
    *,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: the same ops as torchtitan's region."""
    dim = value_TD.shape[-1]
    num_streams = key_TC.shape[-1] // dim
    norm = dict(group_size=dim, eps=eps)
    key_TSD = _grouped_offset_rms_norm(key_TC, norm_key_weight_C, **norm).unflatten(
        -1, (num_streams, dim)
    )
    query_TSD = _grouped_offset_rms_norm(x_TC, norm_query_weight_C, **norm).unflatten(
        -1, (num_streams, dim)
    )
    score_TS = (key_TSD * query_TSD).sum(-1) * dim**-0.5
    score_TS = score_TS.abs().clamp_min(1e-6).sqrt() * score_TS.sign()
    gated_TC = (score_TS.sigmoid().unsqueeze(-1) * value_TD.unsqueeze(-2)).flatten(-2)
    return gated_TC, _grouped_offset_rms_norm(gated_TC, norm_conv_weight_C, **norm)


def ple_gate(
    key_TC: torch.Tensor,
    x_TC: torch.Tensor,
    value_TD: torch.Tensor,
    norm_key_weight_C: torch.Tensor,
    norm_query_weight_C: torch.Tensor,
    norm_conv_weight_C: torch.Tensor,
    *,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate the lexical value into each stream, and normalize the result.

    Args:
        key_TC: The key projection of the n-gram embedding, ``[T, C]``.
        x_TC: The residual streams, ``[T, C]``.
        value_TD: The value projection of the n-gram embedding, ``[T, D]``.
        norm_key_weight_C: The key norm's weight, ``[C]``.
        norm_query_weight_C: The query (residual stream) norm's weight,
            ``[C]``.
        norm_conv_weight_C: The output norm's weight, ``[C]``.
        eps: The three norms' eps.
        backend: ``"native"`` or ``"inductor_triton"``.

    Returns:
        ``(gated_TC, normed_TC)``, each ``[T, C]`` in the inputs' dtype,
        forward and backward, with the numerics ``get_numerics(backend)``
        declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    args = (
        key_TC,
        x_TC,
        value_TD,
        norm_key_weight_C,
        norm_query_weight_C,
        norm_conv_weight_C,
    )
    if backend == Backend.NATIVE.value:
        return native_ple_gate(*args, eps=eps)
    _NUMERICS[backend].check()
    gated_TC, normed_TC = _INDUCTOR_TRITON_REGION(*args, eps=eps)
    return gated_TC, normed_TC
