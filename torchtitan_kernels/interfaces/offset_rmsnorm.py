# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offset RMSNorm: ``(1 + weight_D) * x * rsqrt(mean(x^2, -1) + eps)``.

Copies torchtitan's ``offset_rmsnorm`` local_compile region in Qwen3.5
(``qwen3_5.model.OffsetRMSNorm.forward``): an RMSNorm over the last dim whose
zero-initialized weight scales by ``1 + weight``. It computes in fp32 with an
explicit ``pow``/``mean``/``rsqrt`` and casts the result back to ``x``'s dtype.

Dims: T rows (dynamic): tokens, or the QSA indexer's pooled key blocks for
``indexer.k_layernorm``; H heads, for the per-head norms (the input is
``[T, H, D]``, else ``[T, D]``); D the normalized dim. ``MODEL_DIMS`` lists the
fixed dims of each use in each model that runs the op.

Backends:
    - NATIVE: eager PyTorch, the reference. Reproduces torchtitan's function.
      Default.
    - TRITON: hand-written Triton kernels (``kernels/triton/offset_rmsnorm``)
      that add each row's squares, the backward's sum over D, and the
      weight gradient's sum over rows in the orders of native's ATen
      reductions, and round every op as native's does. Bitwise with native on
      GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0;
      other builds or GPUs can change native's order. Nothing checks the
      target at run time. Inputs the kernels don't take (fewer than 16 rows,
      among others) run native.
"""

import enum

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.interfaces.safety import Safety
from torchtitan_kernels.kernels.triton.offset_rmsnorm import (
    covers as _triton_covers,
    offset_rmsnorm as _triton_offset_rmsnorm,
)

IN_UPSTREAM_TORCHTITAN = True  # see README.md

# Fixed dims per model flavor and use, including observed TP cases. attention_norm,
# ffn_norm and the final norm normalize the residual stream; q_norm and k_norm
# each query and key head. Qwen3.6 27B and 35B-A3B, and Qwen3.8 27B, reuse
# Qwen3.5's 27B and 35B-A3B configs. The Flash Next and Qwen4 flavors are those
# of the text decoder, which their multimodal flavors share.
MODEL_DIMS: dict[str, dict[str, int]] = {
    "Qwen3.5 0.8B attention_norm/ffn_norm/norm": {"D": 1024},
    "Qwen3.5 0.8B q_norm": {"H": 8, "D": 256},
    "Qwen3.5 0.8B k_norm": {"H": 2, "D": 256},
    "Qwen3.5 2B attention_norm/ffn_norm/norm": {"D": 2048},
    "Qwen3.5 2B q_norm": {"H": 8, "D": 256},
    "Qwen3.5 2B k_norm": {"H": 2, "D": 256},
    "Qwen3.5 4B attention_norm/ffn_norm/norm": {"D": 2560},
    "Qwen3.5 4B q_norm": {"H": 16, "D": 256},
    "Qwen3.5 4B k_norm": {"H": 4, "D": 256},
    "Qwen3.5 9B attention_norm/ffn_norm/norm": {"D": 4096},
    "Qwen3.5 9B q_norm": {"H": 16, "D": 256},
    "Qwen3.5 9B k_norm": {"H": 4, "D": 256},
    "Qwen3.5 27B attention_norm/ffn_norm/norm": {"D": 5120},
    "Qwen3.5 27B q_norm": {"H": 24, "D": 256},
    "Qwen3.5 27B k_norm": {"H": 4, "D": 256},
    "Qwen3.5 35B-A3B attention_norm/ffn_norm/norm": {"D": 2048},
    "Qwen3.5 35B-A3B q_norm": {"H": 16, "D": 256},
    "Qwen3.5 35B-A3B k_norm": {"H": 2, "D": 256},
    "Qwen3.5 122B-A10B attention_norm/ffn_norm/norm": {"D": 3072},
    "Qwen3.5 122B-A10B q_norm": {"H": 32, "D": 256},
    "Qwen3.5 122B-A10B k_norm": {"H": 2, "D": 256},
    "Qwen3.5 397B-A17B attention_norm/ffn_norm/norm": {"D": 4096},
    "Qwen3.5 397B-A17B q_norm": {"H": 32, "D": 256},
    "Qwen3.5 397B-A17B k_norm": {"H": 2, "D": 256},
    "Qwen3.6 27B attention_norm/ffn_norm/norm": {"D": 5120},
    "Qwen3.6 27B q_norm": {"H": 24, "D": 256},
    "Qwen3.6 27B (TP4) q_norm": {"H": 6, "D": 256},
    "Qwen3.6 27B k_norm": {"H": 4, "D": 256},
    "Qwen3.6 27B (TP4) k_norm": {"H": 1, "D": 256},
    "Qwen3.6 35B-A3B attention_norm/ffn_norm/norm": {"D": 2048},
    "Qwen3.6 35B-A3B q_norm": {"H": 16, "D": 256},
    "Qwen3.6 35B-A3B (TP2) q_norm": {"H": 8, "D": 256},
    "Qwen3.6 35B-A3B k_norm": {"H": 2, "D": 256},
    "Qwen3.6 35B-A3B (TP2) k_norm": {"H": 1, "D": 256},
    "Qwen3.8 27B attention_norm/ffn_norm/norm": {"D": 5120},
    "Qwen3.8 27B q_norm": {"H": 24, "D": 256},
    "Qwen3.8 27B (TP4) q_norm": {"H": 6, "D": 256},
    "Qwen3.8 27B k_norm": {"H": 4, "D": 256},
    "Qwen3.8 27B (TP4) k_norm": {"H": 1, "D": 256},
    "Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm": {"D": 8192},
    "Qwen3.8 2.4T-A95B q_norm": {"H": 64, "D": 256},
    "Qwen3.8 2.4T-A95B (TP4) q_norm": {"H": 16, "D": 256},
    "Qwen3.8 2.4T-A95B k_norm": {"H": 4, "D": 256},
    "Qwen3.8 2.4T-A95B (TP4) k_norm": {"H": 1, "D": 256},
    "Qwen3.8 Flash Next 125B-A6B q_norm": {"H": 24, "D": 256},
    "Qwen3.8 Flash Next 125B-A6B k_norm": {"H": 2, "D": 256},
    "Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm": {"H": 4, "D": 128},
    "Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm": {"D": 128},
    "Qwen4 35B-A3B q_norm": {"H": 16, "D": 256},
    "Qwen4 35B-A3B k_norm": {"H": 2, "D": 256},
    "Qwen4 35B-A3B indexer.q_layernorm": {"H": 4, "D": 128},
    "Qwen4 35B-A3B indexer.k_layernorm": {"D": 128},
}


class Backend(enum.Enum):
    NATIVE = "native"
    TRITON = "triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

# Per token in math, but eager's mean, and the sum over D in its backward, use
# a reduction schedule chosen from the number of rows: a token's output or
# input gradient can differ in the last bit between batch sizes (seen at D 2560
# to 8192, T 7 to 2048; not at the per-head dims).
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # Bitwise on the target above, so batch variant as native.
    Backend.TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


# What ptxv checked about each kernel backend's launches; tests/test_safety.py
# keeps it equal to the op's record, verification/records/offset_rmsnorm.json.
_SAFETY: dict[str, Safety] = {
    # False claims: see the record's reasons. First: _backward_chain_kernel (backward at
    # Qwen3.5 0.8B attention_norm/ffn_norm/norm @ 129 tokens): ptxv can't check it:
    # error: Error: sass 0x0da0: FFMA2 operand R98.F32x2.HI_LO.NP not modeled `FADD2
    # R88, -R98.F32x2.HI_LO.NP, 1`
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


def native_offset_rmsnorm(
    x_TD: torch.Tensor, weight_D: torch.Tensor, *, eps: float
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    input_dtype = x_TD.dtype
    x_TD = x_TD.float()
    variance_T1 = x_TD.pow(2).mean(-1, keepdim=True)
    x_TD = x_TD * torch.rsqrt(variance_T1 + eps)
    return ((1.0 + weight_D.float()) * x_TD).to(input_dtype)


def offset_rmsnorm(
    x_TD: torch.Tensor,
    weight_D: torch.Tensor,
    *,
    eps: float,
    backend: str = _DEFAULT_BACKEND,
) -> torch.Tensor:
    """RMSNorm over the last dim, scaled by ``1 + weight_D``.

    Args:
        x_TD: The input, ``[T, D]`` or ``[T, H, D]``.
        weight_D: The offset weight, ``[D]``.
        eps: Added to the mean square before the reciprocal square root.
        backend: ``"native"`` or ``"triton"``.

    Returns:
        ``(1 + weight_D) * x_TD * rsqrt(mean(x_TD^2, -1) + eps)`` in ``x_TD``'s
        shape and dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, a mode the backend doesn't support
            (deterministic, batch invariant), or inputs it doesn't support.
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_offset_rmsnorm(x_TD, weight_D, eps=eps)
    _NUMERICS[backend].check()
    if not _triton_covers(x_TD, weight_D):
        # Inputs the kernels don't take: native, which is bitwise with itself.
        return native_offset_rmsnorm(x_TD, weight_D, eps=eps)
    return _triton_offset_rmsnorm(x_TD, weight_D, eps=eps)
