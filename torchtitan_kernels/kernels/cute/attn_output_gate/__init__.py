# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CuTe DSL backend of ``torchtitan_kernels.interfaces.attn_output_gate``.

``kernel.py`` holds the forward and backward kernels; this module registers
them as custom ops with fake implementations, so they trace under
``torch.compile``, and wires the backward into autograd. See README.md.
"""

import torch

from torchtitan_kernels.kernels.cute.attn_output_gate import kernel as _kernel

_NAMESPACE = "torchtitan_kernels_cute"


@torch.library.custom_op(
    f"{_NAMESPACE}::attn_output_gate_forward", mutates_args=(), device_types="cuda"
)
def _forward(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> torch.Tensor:
    return _kernel.forward(out_THV, gate_THV)


@_forward.register_fake
def _(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> torch.Tensor:
    num_tokens, num_heads, head_dim = out_THV.shape
    return out_THV.new_empty(num_tokens, num_heads * head_dim)


@torch.library.custom_op(
    f"{_NAMESPACE}::attn_output_gate_backward", mutates_args=(), device_types="cuda"
)
def _backward(
    out_THV: torch.Tensor, gate_THV: torch.Tensor, grad_TD: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _kernel.backward(out_THV, gate_THV, grad_TD)


@_backward.register_fake
def _(
    out_THV: torch.Tensor, gate_THV: torch.Tensor, grad_TD: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        out_THV.new_empty(out_THV.shape),
        out_THV.new_empty(out_THV.shape),
    )


def _setup_context(ctx, inputs, output) -> None:
    out_THV, gate_THV = inputs
    ctx.save_for_backward(out_THV, gate_THV)


def _backward_autograd(ctx, grad_TD: torch.Tensor):
    out_THV, gate_THV = ctx.saved_tensors
    # The kernel reads the incoming gradient as dense [T, H * V].
    return _backward(out_THV, gate_THV, grad_TD.contiguous())


_forward.register_autograd(_backward_autograd, setup_context=_setup_context)


def attn_output_gate(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> torch.Tensor:
    """``(out_THV * sigmoid(gate_THV))`` as ``[T, H * V]``, forward and backward."""
    return _forward(out_THV, gate_THV)
