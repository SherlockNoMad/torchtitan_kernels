# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.gpt_oss_expand_grouped_bias``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.gpt_oss_expand_grouped_bias import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], output_rows: int) -> list[torch.Tensor]:
    return [kernels.forward(*primals, output_rows)]


def _forward_fake(primals: list[torch.Tensor], output_rows: int) -> list[torch.Tensor]:
    bias_EO = primals[0]
    return [bias_EO.new_empty(output_rows, bias_EO.shape[1])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    output_rows: int,
) -> list[torch.Tensor]:
    """The gradient of ``bias_EO``; ``primals`` is ``[offsets_E]`` alone (the
    op saves only it)."""
    (offsets_E,) = primals
    (grad_RO,) = tangents
    return [kernels.backward(grad_RO.contiguous(), offsets_E, offsets_E.shape[0])]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    output_rows: int,
) -> list[torch.Tensor]:
    (offsets_E,) = primals
    (grad_RO,) = tangents
    return [grad_RO.new_empty(offsets_E.shape[0], grad_RO.shape[1])]


_OP = TritonOp(
    "gpt_oss_expand_grouped_bias",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, None),  # offsets_E takes no gradient
    # The backward reads only offsets_E: the [R, O] output doesn't stay alive
    # for it (native saves only its row index).
    saved_primals=(1,),
    saved_results=(),
)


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
    (out_RO,) = _OP(bias_EO, offsets_E, output_rows=output_rows)
    return out_RO
