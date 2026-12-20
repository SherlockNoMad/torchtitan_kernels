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
    - TRITON: hand-written Triton kernels (``kernels/triton/ple_gate``) whose
      three norms add in the order of native's fp32 RMSNorm, torch's fused
      CuTe-DSL kernel (``torch._native``), and whose other sums add in the
      order of the ATen reductions native runs. Bitwise with native on GB300
      (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl 4.8.1
      and Triton 3.9.0; other builds or GPUs can change native's order.
      Nothing checks the target at run time. Inputs the kernels don't take
      (more than 4 streams, other D, dtypes or layouts, no tokens) run
      native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.ple_gate import (
    covers as _triton_covers,
    ple_gate as _triton_ple_gate,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor, unsharded (TP 1).
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.8 Flash Next 125B-A6B-text": {"S": 4, "D": 2560},
    "Qwen4 35B-A3B": {"S": 4, "D": 2048},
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
# keeps it equal to the op's record, verification/records/ple_gate.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _forward_kernel (forward at Qwen3.8
    # Flash Next 125B-A6B-text @ 1 tokens): ptxv can't check it: error: Error: sass
    # 0x6440: FFMA2 operand R18.F32x2.HI_LO.NP not modeled `FADD2 R12, R12.F32x2.HI_LO,
    # -R18.F32x2.HI_LO.NP`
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
        backend: ``"native"`` or ``"triton"``.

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
    if backend == Backend.NATIVE.value:
        return native_ple_gate(
            key_TC,
            x_TC,
            value_TD,
            norm_key_weight_C,
            norm_query_weight_C,
            norm_conv_weight_C,
            eps=eps,
        )
    _NUMERICS[backend].check()
    primals = (
        key_TC,
        x_TC,
        value_TD,
        norm_key_weight_C,
        norm_query_weight_C,
        norm_conv_weight_C,
    )
    if not _triton_covers(*primals):
        # Inputs the kernels don't take (no model's): native, which is
        # bitwise with itself.
        return native_ple_gate(*primals, eps=eps)
    return _triton_ple_gate(
        key_TC,
        x_TC,
        value_TD,
        norm_key_weight_C,
        norm_query_weight_C,
        norm_conv_weight_C,
        eps=eps,
    )
