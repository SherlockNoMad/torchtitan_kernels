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
    - INDUCTOR_TRITON: Inductor's Triton kernels for the native reference,
      frozen (``kernels/inductor_triton/offset_rmsnorm``), with each row's
      reductions in ATen's order; the weight gradient (a sum over rows), and
      inputs no specialization covers (fewer than 16 rows, other dims), run
      native.
"""

import enum
from typing import Any

import torch

from torchtitan_kernels.interfaces.numerics import Numerics
from torchtitan_kernels.kernels.inductor_triton.offset_rmsnorm import (
    REGION as _INDUCTOR_TRITON_REGION,
)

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
    INDUCTOR_TRITON = "inductor_triton"


_DEFAULT_BACKEND: str = Backend.NATIVE.value

# Per token in math, but eager's mean, and the sum over D in its backward, use
# a reduction schedule chosen from the number of rows: a token's output or
# input gradient can differ in the last bit between batch sizes (seen at D 2560
# to 8192, T 7 to 2048; not at the per-head dims).
_NUMERICS: dict[str, Numerics] = {
    Backend.NATIVE.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
    # The frozen kernels add each row in ATen's order (at 16 rows or more,
    # where its schedule is fixed); everything else runs native. Bitwise with
    # native, so batch invariant only where native is.
    Backend.INDUCTOR_TRITON.value: Numerics(
        is_deterministic=True, is_bitwise=True, is_batch_invariant=False
    ),
}


def get_numerics(backend: str) -> Numerics:
    """The numerics ``backend`` declares; its tests check each claim."""
    return _NUMERICS[backend]


def native_offset_rmsnorm(
    x_TD: torch.Tensor, weight_D: torch.Tensor, *, eps: float
) -> torch.Tensor:
    """Reference implementation: the same ops as torchtitan's region."""
    return native_offset_rmsnorm_with_rsqrt(x_TD, weight_D, eps=eps)[0]


def native_offset_rmsnorm_with_rsqrt(
    x_TD: torch.Tensor, weight_D: torch.Tensor, *, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``native_offset_rmsnorm``, and each row's ``rsqrt(mean(x^2) + eps)``
    (fp32, ``[T, 1]`` or ``[T, H, 1]``, no gradient), which the
    ``inductor_triton`` backend's weight gradient reads."""
    input_dtype = x_TD.dtype
    x_TD = x_TD.float()
    variance_T1 = x_TD.pow(2).mean(-1, keepdim=True)
    rsqrt_T1 = torch.rsqrt(variance_T1 + eps)
    x_TD = x_TD * rsqrt_T1
    return ((1.0 + weight_D.float()) * x_TD).to(input_dtype), rsqrt_T1.detach()


class _NativeWeightGrad(torch.autograd.Function):
    """The identity on the norm's output, whose backward adds ``weight_D``'s
    gradient as native's autograd computes it. That sum over rows adds in an
    order ATen picks from the row count (and the GPU's SM count), so no frozen
    kernel computes it.

    The output is a view of the input, which autograd doesn't let a caller
    modify in place.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,
        out_TD: torch.Tensor,
        x_TD: torch.Tensor,
        weight_D: torch.Tensor,
        rsqrt_T1: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_TD, rsqrt_T1)
        ctx.weight_dtype = weight_D.dtype
        return out_TD.view_as(out_TD)

    @staticmethod
    def backward(ctx: Any, grad_TD: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_TD, rsqrt_T1 = ctx.saved_tensors
        # Native's ops: the backward of (1 + weight.float()) * x_normed sums
        # grad.float() * x_normed to [D] (at::sum_to: keepdim, then a view),
        # and weight.float()'s casts it back. bf16 times fp32 computes what
        # .float() then the product would, without the fp32 copies.
        rows = tuple(range(grad_TD.dim() - 1))
        grad_D = (grad_TD * (x_TD * rsqrt_T1)).sum(rows, keepdim=True)
        return grad_TD, None, grad_D.view(-1).to(ctx.weight_dtype), None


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
        backend: ``"native"`` or ``"inductor_triton"`` (``eps=1e-6`` only).

    Returns:
        ``(1 + weight_D) * x_TD * rsqrt(mean(x_TD^2, -1) + eps)`` in ``x_TD``'s
        shape and dtype, forward and backward, with the numerics
        ``get_numerics(backend)`` declares.

    Raises:
        ValueError: An unknown backend, or a mode the backend doesn't support
            (deterministic, batch invariant).
    """
    if backend not in _NUMERICS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(_NUMERICS)}")
    if backend == Backend.NATIVE.value:
        return native_offset_rmsnorm(x_TD, weight_D, eps=eps)
    _NUMERICS[backend].check()
    spec = _INDUCTOR_TRITON_REGION.covering_specialization([x_TD, weight_D], eps=eps)
    if spec is None:  # fewer than 16 rows, or dims no model uses: the same bits
        return native_offset_rmsnorm(x_TD, weight_D, eps=eps)
    out_TD, rsqrt_T1 = _INDUCTOR_TRITON_REGION.run(
        spec, x_TD, weight_D.detach(), eps=eps
    )
    if torch.is_grad_enabled() and weight_D.requires_grad:
        out_TD = _NativeWeightGrad.apply(out_TD, x_TD, weight_D, rsqrt_T1)
    return out_TD
