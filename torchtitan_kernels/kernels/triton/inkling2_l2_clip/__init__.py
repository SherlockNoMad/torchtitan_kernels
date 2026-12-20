# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.inkling2_l2_clip``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.inkling2_l2_clip import kernels
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(
    primals: list[torch.Tensor], threshold: float, save_norm: bool
) -> list[torch.Tensor]:
    """``out``, then each row's fp32 norm for the backward if ``save_norm``
    (else an empty tensor)."""
    x, *scale = primals
    return list(
        kernels.forward(
            x, scale[0] if scale else None, threshold=threshold, save_norm=save_norm
        )
    )


def _forward_fake(
    primals: list[torch.Tensor], threshold: float, save_norm: bool
) -> list[torch.Tensor]:
    x = primals[0]
    num_rows = x.shape[0] * x.shape[1] if save_norm else 0
    return [torch.empty_like(x), x.new_empty(num_rows, dtype=torch.float32)]


def _backward_scaled(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    threshold: float,
    save_norm: bool,
) -> list[torch.Tensor]:
    """The gradients of ``x`` and ``scale``."""
    x, scale = primals
    grad = tangents[0].contiguous()
    return list(
        kernels.backward_scaled(grad, x, scale, results[0], threshold=threshold)
    )


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    threshold: float,
    save_norm: bool,
) -> list[torch.Tensor]:
    return [torch.empty_like(p) for p in primals]


def _backward_unscaled(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    threshold: float,
    save_norm: bool,
) -> list[torch.Tensor]:
    """The gradient of ``x``."""
    grad = tangents[0].contiguous()
    return [
        kernels.backward_unscaled(grad, primals[0], results[0], threshold=threshold)
    ]


# Primals: x and scale; x alone without a scale (the keys).
_SCALED = TritonOp(
    "inkling2_l2_clip",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward_scaled,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    # x, the scale and the norms, not the output.
    saved_results=(1,),
)
_UNSCALED = TritonOp(
    "inkling2_l2_clip_unscaled",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward_unscaled,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0,),
    # x and the norms, not the output.
    saved_results=(1,),
)


def inkling2_l2_clip(
    x: torch.Tensor, threshold: float, scale: torch.Tensor | None
) -> torch.Tensor:
    """``y * min(1, threshold / (norm(y) + 1e-6))``, ``y = x * scale``, for
    inputs ``kernels.covers`` takes."""
    # The norms only feed the backward: a call autograd won't record (by
    # TritonOp's own test) doesn't write them. The backwards take save_norm
    # with the other scalars; it's True whenever one runs.
    primals = (x,) if scale is None else (x, scale)
    save_norm = torch.is_grad_enabled() and any(p.requires_grad for p in primals)
    op = _UNSCALED if scale is None else _SCALED
    (out,) = op(*primals, threshold=threshold, save_norm=save_norm)
    return out
