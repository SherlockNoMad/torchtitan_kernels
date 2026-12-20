# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.gpt_oss_expand_grouped_bias``.

See README.md for the kernels, their numerics and the target they hold on.

The forward and backward are custom ops, as ``TritonOp`` runs them, but with
an autograd function of their own: ``TritonOp`` saves every output for the
backward, and this op's ``[R, O]`` output, which the backward doesn't read,
would stay alive until the backward (native saves only its row index).
"""

from typing import Any

import torch

from torchtitan_kernels.kernels.custom_ops import define_op, plain_eager
from torchtitan_kernels.kernels.triton.gpt_oss_expand_grouped_bias import kernels


def _forward_fake(
    bias_EO: torch.Tensor, offsets_E: torch.Tensor, output_rows: int
) -> torch.Tensor:
    return bias_EO.new_empty(output_rows, bias_EO.shape[1])


def _backward_fake(
    grad_RO: torch.Tensor, offsets_E: torch.Tensor, num_experts: int
) -> torch.Tensor:
    return grad_RO.new_empty(num_experts, grad_RO.shape[1])


_FORWARD_OP = define_op(
    "torchtitan_kernels_triton",
    "gpt_oss_expand_grouped_bias_forward",
    kernels.forward,
    _forward_fake,
)
_BACKWARD_OP = define_op(
    "torchtitan_kernels_triton",
    "gpt_oss_expand_grouped_bias_backward",
    kernels.backward,
    _backward_fake,
)


def _forward(
    bias_EO: torch.Tensor, offsets_E: torch.Tensor, output_rows: int
) -> torch.Tensor:
    op = kernels.forward if plain_eager((bias_EO, offsets_E)) else _FORWARD_OP
    return op(bias_EO, offsets_E, output_rows)


class _ExpandGroupedBias(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any, bias_EO: torch.Tensor, offsets_E: torch.Tensor, output_rows: int
    ) -> torch.Tensor:
        ctx.save_for_backward(offsets_E)
        ctx.num_experts = bias_EO.shape[0]
        return _forward(bias_EO, offsets_E, output_rows)

    @staticmethod
    def backward(ctx: Any, grad_RO: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (offsets_E,) = ctx.saved_tensors
        grad_RO = grad_RO.contiguous()
        op = kernels.backward if plain_eager((grad_RO, offsets_E)) else _BACKWARD_OP
        return op(grad_RO, offsets_E, ctx.num_experts), None, None


def gpt_oss_expand_grouped_bias(
    bias_EO: torch.Tensor, offsets_E: torch.Tensor, output_rows: int
) -> torch.Tensor:
    """Each expert's bias over the rows it owns, tail rows zero; raises
    ``ValueError`` for inputs the kernels don't take (``kernels.covers``)."""
    if not kernels.covers(bias_EO, offsets_E, output_rows):
        raise ValueError(
            "gpt_oss_expand_grouped_bias (triton) takes a contiguous bf16 or "
            "fp32 CUDA bias_EO [E, O] with 1 <= E <= "
            f"{kernels.MAX_EXPERTS}, a contiguous int32 offsets_E [E] on its "
            f"device, and output_rows >= 0; got bias_EO {bias_EO.dtype} "
            f"{tuple(bias_EO.shape)} (contiguous: {bias_EO.is_contiguous()}), "
            f"offsets_E {offsets_E.dtype} {tuple(offsets_E.shape)}, "
            f"output_rows {output_rows}."
        )
    if torch.is_grad_enabled() and bias_EO.requires_grad:
        return _ExpandGroupedBias.apply(bias_EO, offsets_E, output_rows)
    return _forward(bias_EO, offsets_E, output_rows)
