# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.moe_unpermute_and_unpad``.

The kernels are ``moe_permute_and_pad``'s (``kernels/triton/
moe_permute_and_pad/kernels.py``), run in the other direction; see README.md.
"""

import torch

from torchtitan_kernels.kernels.triton.moe_permute_and_pad import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], num_rows: int) -> list[torch.Tensor]:
    """``out[perm[p]] = routed_output[p]`` for real rows."""
    routed_output_PD, perm_P = primals
    return [kernels.scatter(routed_output_PD, perm_P, num_rows, add_zero=False)]


def _forward_fake(primals: list[torch.Tensor], num_rows: int) -> list[torch.Tensor]:
    routed_output_PD = primals[0]
    return [routed_output_PD.new_empty(num_rows, routed_output_PD.shape[1])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    num_rows: int,
) -> list[torch.Tensor]:
    """The routed output's gradient: the output gradient's rows, zero rows
    for padding."""
    (perm_P,) = primals
    return [kernels.gather(tangents[0], perm_P)]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    num_rows: int,
) -> list[torch.Tensor]:
    grad_RD = tangents[0]
    return [grad_RD.new_empty(primals[0].shape[0], grad_RD.shape[1])]


_OP = TritonOp(
    "moe_unpermute_and_unpad",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, None),
    # The permuted indices, not the routed output (whose gradient's shape
    # they and the tangent give) or the output.
    saved_primals=(1,),
    saved_results=(),
)


def moe_unpermute_and_unpad(
    routed_output_RD: torch.Tensor,
    permuted_indices: torch.Tensor,
    *,
    input_shape: torch.Size,
) -> torch.Tensor:
    """The rows ``[R, D]``; raises ``ValueError`` for inputs the kernels
    don't take (``covers_unpermute``)."""
    num_rows, *feature_shape = input_shape
    if list(feature_shape) != list(routed_output_RD.shape[1:]) or not (
        kernels.covers_unpermute(routed_output_RD, permuted_indices, num_rows)
    ):
        raise ValueError(
            "triton moe_unpermute_and_unpad takes CUDA bf16, fp16 or fp32 rows "
            "[P, D] with contiguous rows, contiguous int32 indices [P] on the "
            "same device and input_shape (R, D); got rows "
            f"{routed_output_RD.dtype} {tuple(routed_output_RD.shape)} stride "
            f"{routed_output_RD.stride()}, indices {permuted_indices.dtype} "
            f"{tuple(permuted_indices.shape)}, input_shape {tuple(input_shape)}"
        )
    (out_RD,) = _OP(routed_output_RD, permuted_indices, num_rows=num_rows)
    return out_RD
