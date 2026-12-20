# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.flux_apply_rope``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.flux_apply_rope import kernels
from torchtitan_kernels.kernels.triton.flux_apply_rope.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return list(kernels.forward(*primals))


def _forward_fake(primals: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.empty_like(primals[0]), torch.empty_like(primals[1])]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    """The gradients of ``xq`` and ``xk``; ``freqs_cis`` takes none."""
    grad_q, grad_k = (t.contiguous() for t in tangents)
    (freqs_cis,) = primals
    return list(kernels.backward(grad_q, grad_k, freqs_cis))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
) -> list[torch.Tensor]:
    # Contiguous, like the tangents the backward makes contiguous (xq's and
    # xk's shapes and dtype).
    return [t.new_empty(t.shape) for t in tangents]


_OP = TritonOp(
    "flux_apply_rope",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=2,
    grads=(0, 1, None),
    # freqs_cis only: not xq, xk or the outputs.
    saved_primals=(2,),
    saved_results=(),
)


def flux_apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotated queries and keys, as native's; raises ``ValueError`` for
    inputs the kernels don't take (``covers``)."""
    if not covers(xq, xk, freqs_cis):
        raise ValueError(
            "triton flux_apply_rope takes contiguous bf16 xq and xk of one "
            "shape [B, L, H, 128] with B, L, H >= 1, and a contiguous bf16 or "
            "fp32 freqs_cis [B, L, 1, 64, 2, 2] that takes no gradient"
        )
    xq_out, xk_out = _OP(xq, xk, freqs_cis)
    return xq_out, xk_out
