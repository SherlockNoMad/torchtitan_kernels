# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.layer_norm``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.layer_norm import kernels
from torchtitan_kernels.kernels.triton.layer_norm.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """The output, then each row's mean and rstd for the backward."""
    x, *params = primals
    weight, bias = params or (None, None)
    return list(kernels.forward(x, weight, bias, eps=eps))


def _forward_fake(primals: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    x = primals[0]
    mean = x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32)
    return [x.new_empty(x.shape), mean, torch.empty_like(mean)]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    """The gradient of ``x``, then of the weight and bias if any."""
    x, *params = primals
    mean, rstd = results
    weight = params[0] if params else None
    return list(kernels.backward(tangents[0].contiguous(), x, weight, mean, rstd))


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    eps: float,
) -> list[torch.Tensor]:
    x, *weight = primals
    if not weight:
        return [x.new_empty(x.shape)]
    (w,) = weight
    # The bias's gradient is allocated like the weight's (both [D]).
    return [x.new_empty(x.shape), w.new_empty(w.shape), w.new_empty(w.shape)]


def _op(name: str, num_primals: int) -> TritonOp:
    return TritonOp(
        name,
        forward=_forward,
        forward_fake=_forward_fake,
        backward=_backward,
        backward_fake=_backward_fake,
        num_outputs=1,
        grads=tuple(range(num_primals)),
        # x and the weight, not the bias; each row's mean and rstd, not the
        # output.
        saved_primals=tuple(range(min(num_primals, 2))),
        saved_results=(1, 2),
    )


_OP = _op("layer_norm", 3)
_OP_WITHOUT_WEIGHT = _op("layer_norm_without_weight", 1)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    normalized_shape: tuple[int, ...],
    eps: float,
) -> torch.Tensor:
    """``F.layer_norm`` as native's; raises ``ValueError`` for inputs the
    kernels don't take (``covers``)."""
    if not covers(x, weight, bias, normalized_shape):
        raise ValueError(
            "triton layer_norm takes bf16 x [..., D] (2-D or 3-D, unit stride "
            "along D, 8-byte aligned if contiguous) with normalized_shape (D,), D "
            "a multiple of 4 up to 8192, and bf16 contiguous aligned weight and "
            "bias [D] or neither"
        )
    if weight is None:
        (out,) = _OP_WITHOUT_WEIGHT(x, eps=eps)
    else:
        (out,) = _OP(x, weight, bias, eps=eps)
    return out
