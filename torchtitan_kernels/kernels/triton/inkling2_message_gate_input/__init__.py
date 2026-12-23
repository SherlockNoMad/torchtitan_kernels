# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of
``torchtitan_kernels.interfaces.inkling2_message_gate_input``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.inkling2_message_gate_input import kernels
from torchtitan_kernels.kernels.triton.inkling2_message_gate_input.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], eps: float, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``out_TG``, then ``rstd_2T`` (fp32, one per row of each input) for the
    backward. ``primals`` are ``x_TD`` and a view of it, then ``message_TD``
    and a view of it (see ``_OP``)."""
    x_TD, _, message_TD, _ = primals
    return list(kernels.forward(x_TD, message_TD, eps=eps, dtype=dtype))


def _forward_fake(
    primals: list[torch.Tensor], eps: float, dtype: torch.dtype
) -> list[torch.Tensor]:
    x_TD = primals[0]
    t, d = x_TD.shape
    return [
        x_TD.new_empty(t, 2 * d, dtype=dtype),
        x_TD.new_empty(2, t, dtype=torch.float32),
    ]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """``x_TD``'s and ``message_TD``'s gradients, each as native's two terms:
    the product's, then the square's."""
    x_TD, message_TD = primals
    grad_TG = tangents[0].contiguous()
    return list(kernels.backward(grad_TG, x_TD, message_TD, results[0]))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    x_TD = primals[0]
    return [x_TD.new_empty(x_TD.shape) for _ in range(4)]


# Native's gradient of each input reaches autograd as two terms, the
# product's (x * rstd) and then the square's (x * x), and autograd adds each
# to what the input's other uses (Inkling2MessageGate's combine, the other
# gates of a shared x_TD) passed before; one summed gradient would round
# differently. So each input is a primal twice, the second time as a view
# (torch.compile doesn't trace one tensor passed twice): the backward's first
# term reaches the input, and its second, through the view's node, comes
# next, as native's do.
_OP = TritonOp(
    "inkling2_message_gate_input",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1, 2, 3),
    # x_TD, message_TD and rstd_2T, not the output.
    saved_primals=(0, 2),
    saved_results=(1,),
)


def inkling2_message_gate_input(
    x_TD: torch.Tensor, message_TD: torch.Tensor, *, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    """The normalized ``x_TD`` and ``message_TD`` side by side in ``dtype``;
    raises ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(x_TD, message_TD, eps=eps, dtype=dtype):
        raise ValueError(
            "triton inkling2_message_gate_input takes fp32 x_TD and message_TD "
            "[T, D] on CUDA with unit stride over D, D a multiple of 4 from 128 "
            "up to where ATen splits a row across warps (8160 from 16 rows), "
            f"and dtype bf16 or fp32; got x_TD {x_TD.dtype}{list(x_TD.shape)} "
            f"stride {x_TD.stride()}, message_TD "
            f"{message_TD.dtype}{list(message_TD.shape)} stride "
            f"{message_TD.stride()}, dtype {dtype}"
        )
    (out_TG,) = _OP(
        x_TD,
        x_TD.view_as(x_TD),
        message_TD,
        message_TD.view_as(message_TD),
        eps=eps,
        dtype=dtype,
    )
    return out_TG
