# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.flux_cat_attn_gelu``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.flux_cat_attn_gelu import kernels
from torchtitan_kernels.kernels.triton.flux_cat_attn_gelu.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    attn_BLD, mlp_BLF = primals
    return [
        attn_BLD.new_empty(*attn_BLD.shape[:2], attn_BLD.shape[2] + mlp_BLF.shape[2])
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """``mlp_BLF``'s gradient; ``attn_BLD``'s is a slice of the tangent
    (``grads``)."""
    grad_BLC = tangents[0]
    if grad_BLC.stride(2) != 1:
        grad_BLC = grad_BLC.contiguous()
    (mlp_BLF,) = primals
    return [kernels.backward(grad_BLC, mlp_BLF)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    (mlp_BLF,) = primals
    return [mlp_BLF.new_empty(mlp_BLF.shape)]


_OP = TritonOp(
    "flux_cat_attn_gelu",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    # attn_BLD's gradient is the output gradient's first D columns.
    grads=(("tangent", 0, 2, 0), 0),
    # mlp_BLF only: not attn_BLD or the output.
    saved_primals=(1,),
    saved_results=(),
)


def flux_cat_attn_gelu(attn_BLD: torch.Tensor, mlp_BLF: torch.Tensor) -> torch.Tensor:
    """``cat(attn_BLD, gelu_tanh(mlp_BLF))`` as native's; raises
    ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(attn_BLD, mlp_BLF):
        raise ValueError(
            "triton flux_cat_attn_gelu takes bf16 attn_BLD [B, L, D] and mlp_BLF "
            "[B, L, F] with unit stride along the last dim and B, L, D, F >= 1; "
            f"got attn_BLD {tuple(attn_BLD.shape)} {attn_BLD.dtype} "
            f"{attn_BLD.stride()}, mlp_BLF {tuple(mlp_BLF.shape)} {mlp_BLF.dtype} "
            f"{mlp_BLF.stride()}"
        )
    (out_BLC,) = _OP(attn_BLD, mlp_BLF)
    return out_BLC
