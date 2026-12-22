# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SwiGLU: ``silu(gate_TF) * up_TF``, with ``gate_up_T2F`` stacking gate and up.

Copies torchtitan's ``fused_binary_activation`` local_compile region with the
``SwiGLU`` activation (``torchtitan.models.common.activation.BinaryActivationFn.__call__``
and ``SwiGLU._activation_fn``): the activation of a feed-forward's or experts'
fused gate-and-up projection, ``w13``.

Dims: T tokens or routed rows (dynamic), F hidden dim. ``MODEL_DIMS`` lists
the fixed dims of each model that runs the op; in an MoE model, one entry per
distinct F: ``dense`` (dense FFN layers), ``routed experts``, ``shared
experts``, or ``experts`` (every expert FFN, routed and shared if any).

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/swiglu``), with ATen's SiLU backward
      (its fma) decomposed in the recipe, so bitwise with native.
    - TRITON: hand-written Triton kernels (``kernels/triton/swiglu``), one
      launch each way, on bf16 pairs with packed fp32 math and libdevice's
      expf and IEEE division by their fast path: half INDUCTOR_TRITON's SM
      instructions per byte. Bitwise with native. At the priority configs'
      shapes, 0.66x to 0.82x INDUCTOR_TRITON's time right after GEMMs (a
      training step's power-capped SM clock) and 0.84x to 0.96x on an idle
      GPU. Takes a contiguous bf16 ``[T, 2, F]``, any T and F; other inputs
      raise ``ValueError``.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.swiglu import (
    REGION as _INDUCTOR_TRITON_REGION,
)
from torchtitan_kernels.kernels.triton.swiglu import swiglu as _triton_swiglu

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor and observed tensor parallelism.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Llama 3 1B": {"F": 8192},
    "Llama 3 3B": {"F": 8192},
    "Llama 3 8B": {"F": 14336},
    "Llama 3 70B": {"F": 28672},
    "Llama 3 70B (TP8)": {"F": 3584},
    "Llama 3 405B": {"F": 53248},
    "Qwen3 0.6B": {"F": 3072},
    "Qwen3 1.7B": {"F": 6144},
    "Qwen3 4B": {"F": 9728},
    "Qwen3 8B": {"F": 12288},
    "Qwen3 14B": {"F": 17408},
    "Qwen3 32B": {"F": 25600},
    "Qwen3 30B-A3B experts": {"F": 768},
    "Qwen3 235B-A22B experts": {"F": 1536},
    "Qwen3.5 0.8B": {"F": 3584},
    "Qwen3.5 2B": {"F": 6144},
    "Qwen3.5 4B": {"F": 9216},
    "Qwen3.5 9B": {"F": 12288},
    "Qwen3.5 27B": {"F": 17408},
    "Qwen3.5 35B-A3B experts": {"F": 512},
    "Qwen3.5 122B-A10B experts": {"F": 1024},
    "Qwen3.5 397B-A17B experts": {"F": 1024},
    "Qwen3.6 27B": {"F": 17408},
    "Qwen3.6 27B (TP4)": {"F": 4352},
    "Qwen3.6 35B-A3B experts": {"F": 512},
    "Qwen3.6 35B-A3B (TP2) shared expert": {"F": 256},
    "Qwen3.8 27B": {"F": 17408},
    "Qwen3.8 27B (TP4)": {"F": 4352},
    "Qwen3.8 2.4T-A95B experts": {"F": 2048},
    "Qwen3.8 2.4T-A95B (TP4) shared expert": {"F": 512},
    "Qwen3.8-Flash-Next 125B-A6B-text experts": {"F": 640},
    "Qwen4 35B-A3B experts": {"F": 512},
    "DeepSeek-V3 16B dense": {"F": 10944},
    "DeepSeek-V3 16B routed experts": {"F": 1408},
    "DeepSeek-V3 16B shared experts": {"F": 2816},
    "DeepSeek-V3 236B dense": {"F": 12288},
    "DeepSeek-V3 236B routed experts": {"F": 1536},
    "DeepSeek-V3 236B shared experts": {"F": 3072},
    "DeepSeek-V3 671B dense": {"F": 18432},
    "DeepSeek-V3 671B experts": {"F": 2048},
    "Kimi K2.7 moonlight-16B-A3B dense": {"F": 11264},
    "Kimi K2.7 moonlight-16B-A3B routed experts": {"F": 1408},
    "Kimi K2.7 moonlight-16B-A3B shared experts": {"F": 2816},
    "Kimi K2.7 Kimi-VL-A3B dense": {"F": 11264},
    "Kimi K2.7 Kimi-VL-A3B routed experts": {"F": 1408},
    "Kimi K2.7 Kimi-VL-A3B shared experts": {"F": 2816},
    "Kimi K2.7 Kimi-K2.5 dense": {"F": 18432},
    "Kimi K2.7 Kimi-K2.5 experts": {"F": 2048},
    "Muse Glimmer 30B": {"F": 19968},
    "Muse Spark 816B-A42B experts": {"F": 4096},
}


class Backend(enum.Enum):
    NATIVE = "native"
    INDUCTOR_TRITON = "inductor_triton"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=True
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_swiglu(
    gate_up_T2F: torch.Tensor, *, offsets: torch.Tensor | None = None
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    del offsets  # torchtitan's region computes every row, padding included.
    gate_TF, up_TF = gate_up_T2F.unbind(-2)
    return torch.nn.functional.silu(gate_TF) * up_TF


def swiglu(
    gate_up_T2F: torch.Tensor,
    *,
    offsets: torch.Tensor | None = None,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """SwiGLU of a fused gate-and-up projection.

    Args:
        gate_up_T2F: ``w13``'s output, ``[T, 2, F]``: ``[:, 0]`` is the gate,
            ``[:, 1]`` the up projection.
        offsets: For routed experts, where each expert's rows end; rows past
            ``offsets[-1]`` are padding. Every backend, like torchtitan's
            region, computes every row and never reads it.
        backend: ``"native"``, ``"inductor_triton"`` or ``"triton"``.

    Returns:
        ``silu(gate_TF) * up_TF``, ``[T, F]``, forward and backward, with the
        numerics ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_swiglu(gate_up_T2F, offsets=offsets)
    _NUMERICS[backend].check()
    if backend == Backend.TRITON.value:
        return _triton_swiglu(gate_up_T2F)
    (hidden_TF,) = _INDUCTOR_TRITON_REGION(gate_up_T2F)
    return hidden_TF
