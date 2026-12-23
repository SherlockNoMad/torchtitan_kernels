# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.attn_output_gate``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.attn_output_gate import kernels
from torchtitan_kernels.kernels.triton.attn_output_gate.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [kernels.forward(*primals)]


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    out_THV, _ = primals
    num_tokens, num_heads, head_dim = out_THV.shape
    return [out_THV.new_empty(num_tokens, num_heads * head_dim)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    return list(kernels.backward(tangents[0].contiguous(), *primals))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    out_THV, _ = primals
    return [out_THV.new_empty(out_THV.shape), out_THV.new_empty(out_THV.shape)]


_OP = TritonOp(
    "attn_output_gate",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    # The backward recomputes the sigmoid from the gate; the output isn't
    # kept.
    saved_results=(),
)


def run(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> torch.Tensor:
    """native's ``attn_output_gate`` on inputs ``covers`` takes, unchecked
    (the interface checks them once)."""
    (out_TD,) = _OP(out_THV, gate_THV)
    return out_TD


def attn_output_gate(out_THV: torch.Tensor, gate_THV: torch.Tensor) -> torch.Tensor:
    """native's ``attn_output_gate``; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    if not covers(out_THV, gate_THV):
        raise ValueError(
            "triton attn_output_gate takes bf16 CUDA out_THV and gate_THV "
            "[T, H, V] (out_THV contiguous or a contiguous [H, T, V] "
            "transposed, gate_THV contiguous or the second half of a "
            f"contiguous [T, H, 2V]), T, H >= 1, 1 <= V <= "
            f"{kernels.MAX_HEAD_DIM}; got {tuple(out_THV.shape)} "
            f"{out_THV.dtype} {out_THV.stride()}, {tuple(gate_THV.shape)} "
            f"{gate_THV.dtype} {gate_THV.stride()}"
        )
    return run(out_THV, gate_THV)
