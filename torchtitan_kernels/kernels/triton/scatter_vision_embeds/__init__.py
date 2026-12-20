# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.scatter_vision_embeds``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.runtime import TritonOp
from torchtitan_kernels.kernels.triton.scatter_vision_embeds import kernels
from torchtitan_kernels.kernels.triton.scatter_vision_embeds.kernels import covers


def _runs(
    positions: list[int], num_tokens: int, vision_embeds: torch.Tensor
) -> torch.Tensor | tuple[int, ...]:
    """The run table, checked: on the GPU for many runs, else as arguments."""
    table = kernels.run_table(positions, num_tokens, vision_embeds.shape[0])
    if kernels.table_on_gpu(len(positions) // 2):
        return kernels.upload(table, vision_embeds.device)
    return kernels.arg_runs(table)


def _forward(
    primals: list[torch.Tensor], positions: list[int], positive_zero: bool
) -> list[torch.Tensor]:
    """The output, then the run table on the GPU for the backward (empty if the
    runs go as arguments, which the backward computes again)."""
    inputs_embeds, vision_embeds = primals
    runs = _runs(positions, inputs_embeds.shape[0], vision_embeds)
    out = kernels.forward(inputs_embeds, vision_embeds, runs)
    if not isinstance(runs, torch.Tensor):
        runs = inputs_embeds.new_empty(0, dtype=torch.int32)
    return [out, runs]


def _forward_fake(
    primals: list[torch.Tensor], positions: list[int], positive_zero: bool
) -> list[torch.Tensor]:
    inputs_embeds = primals[0]
    num_entries = len(positions) // 2
    table_size = (
        3 * kernels.num_table_runs(num_entries)
        if kernels.table_on_gpu(num_entries)
        else 0
    )
    return [
        torch.empty_like(inputs_embeds),
        inputs_embeds.new_empty(table_size, dtype=torch.int32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    positions: list[int],
    positive_zero: bool,
) -> list[torch.Tensor]:
    """The gradients of ``inputs_embeds`` and ``vision_embeds``."""
    (vision_embeds,) = primals
    (runs,) = results
    (grad,) = tangents
    if not runs.numel():
        runs = _runs(positions, grad.shape[0], vision_embeds)
    grad_inputs, grad_vision = kernels.backward(
        grad.contiguous(), vision_embeds, runs, positive_zero
    )
    return [grad_inputs, grad_vision]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    positions: list[int],
    positive_zero: bool,
) -> list[torch.Tensor]:
    (grad,) = tangents
    return [grad.new_empty(grad.shape), torch.empty_like(primals[0])]


_OP = TritonOp(
    "scatter_vision_embeds",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    # vision_embeds and the run table: not inputs_embeds, whose gradient's
    # shape the tangent gives, or the output.
    saved_primals=(1,),
    saved_results=(1,),
)


def scatter_vision_embeds(
    inputs_embeds: torch.Tensor,
    vision_embeds: torch.Tensor,
    *,
    vision_positions: list[tuple[int, int, int]],
) -> torch.Tensor:
    """``inputs_embeds`` with the runs' vision rows written in; raises
    ``ValueError`` for inputs the kernels don't take (``covers``) and for runs
    that don't consume exactly ``V`` vision rows, leave the sequence or
    overlap."""
    if not covers(inputs_embeds, vision_embeds):
        raise ValueError(
            "triton scatter_vision_embeds takes contiguous CUDA inputs_embeds "
            "[T, D] (T >= 1) and vision_embeds [V, D], each bf16, fp16 or fp32"
        )
    # Each entry's start and length; the custom op checks them.
    positions = [
        value for _, start, length in vision_positions for value in (start, length)
    ]
    # Native sums one zero-padded vision gradient per entry, so with two
    # entries or more a -0.0 in it becomes +0.0.
    positive_zero = len(vision_positions) >= 2
    (out,) = _OP(
        inputs_embeds, vision_embeds, positions=positions, positive_zero=positive_zero
    )
    return out
