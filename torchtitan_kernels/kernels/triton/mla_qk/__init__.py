# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.mla_qk``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.triton.mla_qk import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _key_shape(k_pe_TR: torch.Tensor) -> tuple[int, int, int]:
    # The rotated key is [T, 1, R], as native's.
    return (k_pe_TR.shape[0], 1, k_pe_TR.shape[1])


def _outputs_fake(q_THK: torch.Tensor, k_pe_TR: torch.Tensor) -> list[torch.Tensor]:
    return [
        torch.empty_like(q_THK, memory_format=torch.contiguous_format),
        k_pe_TR.new_empty(_key_shape(k_pe_TR)),
    ]


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    q_THK, k_pe_TR, positions_T, cache_PF = primals
    return kernels.mla_qk(
        q_THK,
        k_pe_TR,
        positions_T,
        cache_PF,
        conjugate=False,
        key_shape=_key_shape(k_pe_TR),
    )


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return _outputs_fake(primals[0], primals[1])


def _forward_without_positions(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    q_THK, k_pe_TR, cache_PF = primals
    return kernels.mla_qk(
        q_THK, k_pe_TR, None, cache_PF, conjugate=False, key_shape=_key_shape(k_pe_TR)
    )


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The query's and key's gradients: the output gradients with their rope
    columns rotated by the conjugate. ``primals`` is ``[positions_T,
    cache_PF]``, or ``[cache_PF]`` without positions (the op saves only
    them)."""
    positions_T, cache_PF = primals if len(primals) == 2 else (None, *primals)
    grad_q_out, grad_k_out = tangents
    num_tokens, _, rope_dim = grad_k_out.shape
    return kernels.mla_qk(
        grad_q_out,
        grad_k_out[:, 0],
        positions_T,
        cache_PF,
        conjugate=True,
        key_shape=(num_tokens, rope_dim),
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    grad_q_out, grad_k_out = tangents
    return [
        torch.empty_like(grad_q_out, memory_format=torch.contiguous_format),
        grad_k_out.new_empty(grad_k_out.shape[0], grad_k_out.shape[2]),
    ]


# The backward reads only the positions and the cache.
_OP = TritonOp(
    "mla_qk",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, None, None),  # positions and the cache take no gradient
    saved_primals=(2, 3),
    saved_results=(),
)
# Without positions: token t takes the cache's row t.
_OP_WITHOUT_POSITIONS = TritonOp(
    "mla_qk_without_positions",
    forward=_forward_without_positions,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, None),
    saved_primals=(2,),
    saved_results=(),
)


def _describe(x: torch.Tensor | None) -> str:
    if x is None:
        return "None"
    return (
        f"{x.dtype} {tuple(x.shape)} stride {x.stride()} on {x.device} "
        f"(requires grad: {x.requires_grad})"
    )


def mla_qk(
    q_THK: torch.Tensor,
    k_pe_TR: torch.Tensor,
    positions_T: torch.Tensor | None,
    cache_PF: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The query with its rope columns rotated and the rotated key; raises
    ``ValueError`` for inputs the kernel doesn't take (``kernels.covers``)."""
    if not kernels.covers(q_THK, k_pe_TR, positions_T, cache_PF):
        raise ValueError(
            "mla_qk (triton) takes CUDA tensors on one device: a bf16 query "
            "[T, H, N + R] and rope key [T, R] with H > 0, N and R even and "
            "R > 0, contiguous int64 positions_T [T] (or None with T at most "
            "P), and a contiguous complex64 cache_PF [P, R / 2] that takes no "
            f"gradient; got q_THK {_describe(q_THK)}, k_pe_TR "
            f"{_describe(k_pe_TR)}, positions_T {_describe(positions_T)}, "
            f"cache_PF {_describe(cache_PF)}."
        )
    if positions_T is None:
        return _OP_WITHOUT_POSITIONS(q_THK, k_pe_TR, cache_PF)
    return _OP(q_THK, k_pe_TR, positions_T, cache_PF)
