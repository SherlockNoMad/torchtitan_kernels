# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.cos_sin_vision_rope``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.triton.cos_sin_vision_rope import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    query, key, rope_cache = primals
    return list(
        kernels.rotate(
            kernels.row_layout(query),
            kernels.row_layout(key),
            rope_cache,
            backward=False,
        )
    )


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    query, key, _ = primals
    return [query.new_empty(query.shape), key.new_empty(key.shape)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The query's and key's gradients: the output gradients rotated back.
    ``primals`` is ``[rope_cache]`` alone (the op saves only it)."""
    (rope_cache,) = primals
    grad_query, grad_key = (kernels.row_layout(g) for g in tangents)
    return list(kernels.rotate(grad_query, grad_key, rope_cache, backward=True))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return [g.new_empty(g.shape) for g in tangents]


_OP = TritonOp(
    "cos_sin_vision_rope",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, None),  # rope_cache takes no gradient
    # The backward reads only rope_cache (its cos and sin), as native's
    # products' backward does.
    saved_primals=(2,),
    saved_results=(),
)


def cos_sin_vision_rope(
    query: torch.Tensor, key: torch.Tensor | None, rope_cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The query and key rotated by ``rope_cache``; raises ``ValueError`` for
    inputs the kernel doesn't take (``kernels.covers``)."""
    if not kernels.covers(query, key, rope_cache):
        raise ValueError(
            "cos_sin_vision_rope (triton) takes CUDA tensors on one device: a "
            "bf16 query and key of one shape [T, H, D] with D even, and a "
            "contiguous fp32 rope_cache [T, 1, 2D] that takes no gradient; got "
            f"query {query.dtype} {tuple(query.shape)} on {query.device}, key "
            + (
                "None"
                if key is None
                else f"{key.dtype} {tuple(key.shape)} on {key.device}"
            )
            + f", rope_cache {rope_cache.dtype} {tuple(rope_cache.shape)} on "
            f"{rope_cache.device} (contiguous: {rope_cache.is_contiguous()}, "
            f"requires grad: {rope_cache.requires_grad})."
        )
    query_out, key_out = _OP(query, key, rope_cache)
    return query_out, key_out
