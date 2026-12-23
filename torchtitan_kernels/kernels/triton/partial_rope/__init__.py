# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.partial_rope``.

See README.md for the kernel, its numerics and the target it holds on.
"""

from collections.abc import Sequence

import torch

from torchtitan_kernels.kernels.triton.partial_rope import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], mrope_section: list[int]
) -> list[torch.Tensor]:
    query_TND, key_TKD, positions, cache_PC = primals
    return kernels.rotate(
        query_TND,
        key_TKD,
        positions,
        cache_PC,
        mrope_section=mrope_section,
        backward=False,
    )


def _forward_fake(
    primals: list[torch.Tensor], mrope_section: list[int]
) -> list[torch.Tensor]:
    return [
        torch.empty_like(x, memory_format=torch.contiguous_format) for x in primals[:2]
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    mrope_section: list[int],
) -> list[torch.Tensor]:
    """The query's and key's gradients from their outputs'. ``primals`` is
    ``[positions, cache_PC]`` (the op saves only them)."""
    positions, cache_PC = primals
    grad_query, grad_key = tangents
    return kernels.rotate(
        grad_query,
        grad_key,
        positions,
        cache_PC,
        mrope_section=mrope_section,
        backward=True,
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    mrope_section: list[int],
) -> list[torch.Tensor]:
    return [
        torch.empty_like(g, memory_format=torch.contiguous_format) for g in tangents
    ]


# The backward reads the positions and the cache (native's saves the gathered
# rows; the kernel gathers them again).
_OP = TritonOp(
    "partial_rope",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, None, None),  # positions and the cache take no gradient
    saved_primals=(2, 3),
    saved_results=(),
)


def _describe(x: torch.Tensor | None) -> str:
    if x is None:
        return "None"
    return (
        f"{x.dtype} {tuple(x.shape)} stride {x.stride()} on {x.device} "
        f"(requires grad: {x.requires_grad})"
    )


def partial_rope(
    query_TND: torch.Tensor,
    key_TKD: torch.Tensor,
    positions: torch.Tensor | None,
    cache_PC: torch.Tensor,
    *,
    mrope_section: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The query and key with their first R channels per head rotated; raises
    ``ValueError`` for inputs the kernel doesn't take (``kernels.covers``)."""
    if not kernels.covers(query_TND, key_TKD, positions, cache_PC, mrope_section):
        raise ValueError(
            "partial_rope (triton) takes CUDA tensors on one device: a bf16 "
            "query [T, N, D] and key [T, K, D], contiguous int64 positions [T] "
            "or [T, 3], and a contiguous fp32 cache_PC [P, 2 R] that takes no "
            "gradient, with R even and at most D, and an mrope_section whose "
            "height and width columns fall in the first R / 2; got query "
            f"{_describe(query_TND)}, key {_describe(key_TKD)}, positions "
            f"{_describe(positions)}, cache_PC {_describe(cache_PC)}, "
            f"mrope_section {tuple(mrope_section)}."
        )
    query_out_TND, key_out_TKD = _OP(
        query_TND, key_TKD, positions, cache_PC, mrope_section=list(mrope_section)
    )
    return query_out_TND, key_out_TKD
