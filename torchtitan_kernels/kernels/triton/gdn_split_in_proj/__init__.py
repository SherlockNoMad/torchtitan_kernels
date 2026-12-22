# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.gdn_split_in_proj``.

See README.md for the kernel, its numerics and the target it holds on.
"""

import torch

from torchtitan_kernels.kernels.triton.gdn_split_in_proj import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], split_sizes: list[int], value_head_dim: int
) -> list[torch.Tensor]:
    (projected_TC,) = primals
    return kernels.split(projected_TC, split_sizes, value_head_dim)


def _forward_fake(
    primals: list[torch.Tensor], split_sizes: list[int], value_head_dim: int
) -> list[torch.Tensor]:
    (projected_TC,) = primals
    num_tokens, num_channels = projected_TC.shape
    num_key_heads = num_channels // sum(split_sizes)
    q, k, v, z, a, b = (num_key_heads * s for s in split_sizes)
    new = projected_TC.new_empty
    return [
        new(num_tokens, q + k + v),
        new(num_tokens, a),
        new(num_tokens, b),
        new(num_tokens, z // value_head_dim, value_head_dim),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    split_sizes: list[int],
    value_head_dim: int,
) -> list[torch.Tensor]:
    """``projected_TC``'s gradient, from the four outputs' (it reads nothing
    the forward saved)."""
    return [kernels.merge(*tangents, split_sizes)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    split_sizes: list[int],
    value_head_dim: int,
) -> list[torch.Tensor]:
    grad_qkv = tangents[0]
    num_key_heads = grad_qkv.shape[1] // sum(split_sizes[:3])
    return [grad_qkv.new_empty(grad_qkv.shape[0], num_key_heads * sum(split_sizes))]


_OP = TritonOp(
    "gdn_split_in_proj",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=4,
    grads=(0,),
    # The backward copies the output gradients back; it reads no input or
    # output.
    saved_primals=(),
    saved_results=(),
)


def _describe(x: object) -> str:
    if not isinstance(x, torch.Tensor):
        return repr(x)
    return f"{x.dtype} {tuple(x.shape)} stride {x.stride()} on {x.device}"


def gdn_split_in_proj(
    projected_TC: torch.Tensor, split_sizes: list[int], value_head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(mixed_qkv_TQ, a_TH, b_TH, gate_THV)``; raises ``ValueError`` for
    inputs the kernel doesn't take (``kernels.covers``)."""
    split_sizes = list(split_sizes)
    if not kernels.covers(projected_TC, split_sizes, value_head_dim):
        raise ValueError(
            "gdn_split_in_proj (triton) takes a 2-D CUDA projected_TC of "
            "bf16, fp16 or fp32, six positive split_sizes whose sum divides "
            "its channels, and a value_head_dim that divides every key head's "
            f"z channels; got projected_TC {_describe(projected_TC)}, "
            f"split_sizes {split_sizes}, value_head_dim {value_head_dim!r}."
        )
    return _OP(projected_TC, split_sizes=split_sizes, value_head_dim=value_head_dim)
