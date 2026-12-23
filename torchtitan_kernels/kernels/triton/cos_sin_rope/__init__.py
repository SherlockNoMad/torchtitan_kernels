# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.cos_sin_rope``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.triton.cos_sin_rope import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    query_TNR, key_TKR, positions_T, cache_PC = primals
    return kernels.rotate(query_TNR, key_TKR, positions_T, cache_PC, backward=False)


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [
        torch.empty_like(x, memory_format=torch.contiguous_format) for x in primals[:2]
    ]


def _query_forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    query_TNR, positions_T, cache_PC = primals
    return kernels.rotate(query_TNR, None, positions_T, cache_PC, backward=False)


def _query_forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0], memory_format=torch.contiguous_format)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The query's (and key's) gradients from their outputs'. ``primals`` is
    ``[positions_T, cache_PC]`` (the op saves only them)."""
    positions_T, cache_PC = primals
    grad_query, grad_key = (*tangents, None)[:2]
    return kernels.rotate(grad_query, grad_key, positions_T, cache_PC, backward=True)


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [
        torch.empty_like(g, memory_format=torch.contiguous_format) for g in tangents
    ]


# The backward reads the positions and the cache (native's saves the gathered
# rows; the kernel gathers them again).
_OP = TritonOp(
    "cos_sin_rope",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, None, None),  # positions and the cache take no gradient
    saved_primals=(2, 3),
    saved_results=(),
)
# The query alone (no key): the same kernel, one tensor.
_QUERY_OP = TritonOp(
    "cos_sin_rope_query",
    forward=_query_forward,
    forward_fake=_query_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, None, None),
    saved_primals=(1, 2),
    saved_results=(),
)


def _describe(x: torch.Tensor | None) -> str:
    if x is None:
        return "None"
    return (
        f"{x.dtype} {tuple(x.shape)} stride {x.stride()} on {x.device} "
        f"(requires grad: {x.requires_grad})"
    )


def cos_sin_rope(
    query_TNR: torch.Tensor,
    key_TKR: torch.Tensor | None,
    positions_T: torch.Tensor | None,
    cache_PC: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """The query (and key) rotated by each token's cache row, as a tuple;
    raises ``ValueError`` for inputs the kernel doesn't take
    (``kernels.covers``)."""
    if not kernels.covers(query_TNR, key_TKR, positions_T, cache_PC):
        raise ValueError(
            "cos_sin_rope (triton) takes CUDA tensors on one device: a bf16 "
            "query [T, N, R] and key [T, K, R] (or None) with R even, "
            "contiguous int64 positions_T [T], and a contiguous fp32 "
            "cache_PC [P, 2 R] that takes no gradient; got query "
            f"{_describe(query_TNR)}, key {_describe(key_TKR)}, positions_T "
            f"{_describe(positions_T)}, cache_PC {_describe(cache_PC)}."
        )
    if key_TKR is None:
        return _QUERY_OP(query_TNR, positions_T, cache_PC)
    return _OP(query_TNR, key_TKR, positions_T, cache_PC)
