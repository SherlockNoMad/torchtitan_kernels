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


def _forward_cast(
    primals: list[torch.Tensor], threshold: float, save_norm: bool
) -> list[torch.Tensor]:
    """``_forward`` for a bf16 scale cast outside the op: primals ``(x,
    scale.float(), scale)``, the loads from the bf16 scale (same values)."""
    x, _, scale = primals
    return list(kernels.forward(x, scale, threshold=threshold, save_norm=save_norm))


def _forward_cast_fake(
    primals: list[torch.Tensor], threshold: float, save_norm: bool
) -> list[torch.Tensor]:
    return _forward_fake(primals[:1], threshold, save_norm)


def _backward_cast(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    threshold: float,
    save_norm: bool,
) -> list[torch.Tensor]:
    """The gradients of ``x`` and of the fp32 cast of the scale (saved
    primals: ``x`` and the bf16 scale)."""
    x, scale = primals
    grad = tangents[0].contiguous()
    return list(
        kernels.backward_scaled(
            grad, x, scale, results[0], threshold=threshold, grad_dtype=torch.float32
        )
    )


def _backward_cast_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    threshold: float,
    save_norm: bool,
) -> list[torch.Tensor]:
    x, scale = primals
    return [torch.empty_like(x), torch.empty_like(scale, dtype=torch.float32)]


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
# Primals: x, a bf16 scale's fp32 cast (taking the gradient) and the bf16
# scale itself, detached (the loads).
_SCALED_CAST = TritonOp(
    "inkling2_l2_clip_cast_scale",
    forward=_forward_cast,
    forward_fake=_forward_cast_fake,
    backward=_backward_cast,
    backward_fake=_backward_cast_fake,
    num_outputs=1,
    grads=(0, 1, None),
    saved_primals=(0, 2),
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
    save_norm = torch.is_grad_enabled() and (
        x.requires_grad or (scale is not None and scale.requires_grad)
    )
    if save_norm and scale is not None and scale.dtype != torch.float32:
        # A bf16 scale (FSDP's unsharded parameter) reaches autograd through
        # an fp32 cast, as native's scale.float(): the op takes the cast for
        # its gradient (fp32, which the cast's backward rounds to the bf16
        # the kernels stored before) and reads the bf16 scale, detached, for
        # its loads. Native's graph then decides how the gradients of a scale
        # used by several calls (Inkling 2 Mini's recurrent layers) add up
        # and reach FSDP's reduce-scatter; with the op taking the parameter
        # directly they added up in another order and precision. A call
        # autograd won't record (inference) skips the cast, a kernel launch
        # of its own: the forward reads the bf16 scale either way.
        primals = (x, scale.float(), scale.detach())
        op = _SCALED_CAST
    else:
        primals = (x,) if scale is None else (x, scale)
        op = _UNSCALED if scale is None else _SCALED
    (out,) = op(*primals, threshold=threshold, save_norm=save_norm)
    return out
