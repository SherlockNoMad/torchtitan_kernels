# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Triton backend of ``torchtitan_kernels.interfaces.muse_spark_attention_output``.

See README.md for the kernels, their numerics and the target they hold on.
"""

import torch

from torchtitan_kernels.kernels.triton.muse_spark_attention_output import kernels
from torchtitan_kernels.kernels.triton.muse_spark_attention_output.kernels import covers
from torchtitan_kernels.kernels.triton.runtime import TritonOp


def _forward(primals: list[torch.Tensor], norm_eps: float) -> list[torch.Tensor]:
    """``out_TO``, then the per-head ``rstd_R`` (fp32) for the backward."""
    output_TNH, *gate = primals
    return list(kernels.forward(output_TNH, *(gate or [None]), norm_eps=norm_eps))


def _forward_fake(primals: list[torch.Tensor], norm_eps: float) -> list[torch.Tensor]:
    output_TNH = primals[0]
    num_tokens, num_heads, head_dim = output_TNH.shape
    out_TO = output_TNH.new_empty(num_tokens, num_heads * head_dim)
    rstd_R = output_TNH.new_empty(num_tokens * num_heads, dtype=torch.float32)
    return [out_TO, rstd_R]


def _backward(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    norm_eps: float,
) -> list[torch.Tensor]:
    """``output_TNH``'s gradient, then the gate's if there is a gate."""
    output_TNH, *gate = primals
    grad_TO = tangents[0].contiguous()
    grads = kernels.backward(grad_TO, output_TNH, *(gate or [None]), results[0])
    return [g for g in grads if g is not None]


def _backward_fake(
    primals: list[torch.Tensor],
    results: list[torch.Tensor],
    tangents: list[torch.Tensor],
    norm_eps: float,
) -> list[torch.Tensor]:
    output_TNH = primals[0]
    return [
        torch.empty(output_TNH.shape, dtype=output_TNH.dtype, device=output_TNH.device)
    ] + [torch.empty_like(g) for g in primals[1:]]


# With a gate the primals are (output_TNH, output_gate_TO); without, one.
_GATED_OP = TritonOp(
    "muse_spark_attention_output_gated",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0, 1),
    saved_results=(1,),  # not out_TO
)
_UNGATED_OP = TritonOp(
    "muse_spark_attention_output_ungated",
    forward=_forward,
    forward_fake=_forward_fake,
    backward=_backward,
    backward_fake=_backward_fake,
    num_outputs=1,
    grads=(0,),
    saved_results=(1,),
)


def muse_spark_attention_output(
    output_TNH: torch.Tensor,
    output_gate_TO: torch.Tensor | None,
    *,
    norm_eps: float,
) -> torch.Tensor:
    """``rms_norm(output_TNH).reshape(T, N * H) * sigmoid(output_gate_TO)``;
    raises ``ValueError`` for inputs the kernels don't take (``covers``)."""
    if not covers(output_TNH, output_gate_TO):
        raise ValueError(
            "triton muse_spark_attention_output takes bf16 output_TNH [T, N, H] "
            "with T, N >= 1, contiguous heads, H a multiple of 8, 16-byte aligned "
            "if contiguous, and a contiguous bf16 gate [T, N * H] or None"
        )
    if output_gate_TO is None:
        (out_TO,) = _UNGATED_OP(output_TNH, norm_eps=norm_eps)
    else:
        (out_TO,) = _GATED_OP(output_TNH, output_gate_TO, norm_eps=norm_eps)
    return out_TO
