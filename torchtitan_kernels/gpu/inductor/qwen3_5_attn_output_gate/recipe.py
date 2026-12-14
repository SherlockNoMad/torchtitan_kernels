# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.gpu.inductor.generate`` generates this kernel."""

import inspect

import torch

from torchtitan.models.qwen3_5.model import Qwen35Attention

KERNEL_OVERRIDE = "qwen3_5_attn_output_gate"
# The eager function the override declares (unwrap the @kernel_override wrapper).
REFERENCE = inspect.unwrap(Qwen35Attention._apply_output_gate)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division).
INDUCTOR_CONFIG = {"strict_pointwise": True}


def _sigmoid_backward_as_eager(grad_out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``sigmoid_backward`` rounded as ATen's CUDA kernel rounds it.

    ATen computes ``grad_out * (1 - y) * y`` in the input dtype, rounding each
    step; Inductor's decomposition computes ``grad_out * (y * (1 - y))`` in fp32
    and rounds once, even with ``strict_pointwise``.
    """
    # TODO: upstream to Inductor's strict_pointwise mode.
    dtype = grad_out.dtype
    one_minus_y = (1 - y.float()).to(dtype)
    return ((grad_out.float() * one_minus_y.float()).to(dtype).float() * y.float()).to(
        dtype
    )


DECOMPOSITIONS = {torch.ops.aten.sigmoid_backward.default: _sigmoid_backward_as_eager}

# Both inputs' token dim is symbolic, so one specialization covers any token count.
DYNAMIC_DIMS = [(0, 0), (1, 0)]

SPECIALIZATIONS = {
    # Qwen3.5 debugmodel: 4 heads of 64.
    "h4_v64_bf16": dict(
        num_tokens=2048, num_heads=4, head_dim=64, dtype=torch.bfloat16
    ),
    # Qwen3.5 flavors with 16 heads of 256 (per rank, without TP).
    "h16_v256_bf16": dict(
        num_tokens=4096, num_heads=16, head_dim=256, dtype=torch.bfloat16
    ),
}

# Token counts each specialization is checked at, besides the one it compiles at.
VERIFY_NUM_TOKENS = (2, 7, 1000, 8192)


def make_primals(
    *, num_tokens: int, num_heads: int, head_dim: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``out_THV`` and ``gate_THV``, laid out as ``Qwen35Attention.forward`` makes them.

    ``out_THV`` is the inner attention output (contiguous); ``gate_THV`` is the
    second half of the ``[T, H, 2V]`` query/gate projection, a strided view.
    """
    out_THV = torch.randn(num_tokens, num_heads, head_dim, device="cuda", dtype=dtype)
    xq_gate_THC = torch.randn(
        num_tokens, num_heads, 2 * head_dim, device="cuda", dtype=dtype
    )
    _, gate_THV = xq_gate_THC.chunk(2, dim=-1)
    return [out_THV.requires_grad_(True), gate_THV.detach().requires_grad_(True)]
