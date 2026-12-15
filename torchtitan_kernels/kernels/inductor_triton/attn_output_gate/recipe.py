# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.attn_output_gate import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_attn_output_gate,
)

REFERENCE = native_attn_output_gate
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division).
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}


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

# Every dim is symbolic, so one specialization per gate layout covers every
# token count, head count, head dim, and gate head stride up to 2^31 - 1
# elements, and one compiled at 2^31 elements (int64 indexing) covers the
# rest. Their sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "bf16": dict(num_tokens=4096, num_heads=16, head_dim=256, dtype=torch.bfloat16),
    # A contiguous gate (a separate gate projection, or a dense copy of the
    # strided one): the strided compile assumes the gate's head stride isn't V.
    "bf16_contiguous_gate": dict(
        num_tokens=4096,
        num_heads=16,
        head_dim=256,
        dtype=torch.bfloat16,
        contiguous_gate=True,
    ),
    "bf16_int64_indexing": dict(
        num_tokens=2**19, num_heads=16, head_dim=256, dtype=torch.bfloat16
    ),
    "bf16_contiguous_gate_int64_indexing": dict(
        num_tokens=2**19,
        num_heads=16,
        head_dim=256,
        dtype=torch.bfloat16,
        contiguous_gate=True,
    ),
}

# The token dims, (input index, dim): the dims a model specialization keeps
# dynamic.
TOKEN_DIMS = [(0, 0), (1, 0)]

# Candidates with each model's head shape fixed, per gate layout; generate keeps
# those that beat the generic specializations.
MODEL_SPECIALIZATIONS = {
    f"bf16_h{h}_v{v}"
    + ("_contiguous_gate" if contiguous_gate else ""): dict(
        num_tokens=16384,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        contiguous_gate=contiguous_gate,
    )
    for h, v in sorted({(d["H"], d["V"]) for d in MODEL_DIMS.values()})
    for contiguous_gate in (False, True)
}

# Shapes the launch configs are tuned at: every model's head shape, in both
# gate layouts, at 4k to 1M tokens, up to 2^31 elements. Tuning a shape holds
# copies of every launch's arguments and outputs (2^32 elements ran out of a
# 277 GiB GPU); beyond 2^31 the kernels are bandwidth-bound, so the largest
# tuned size's config serves.
TUNE_CASES = [
    dict(
        num_tokens=t,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        contiguous_gate=contiguous_gate,
    )
    for h, v in sorted({(d["H"], d["V"]) for d in MODEL_DIMS.values()})
    for contiguous_gate in (False, True)
    for t in (2**i for i in range(12, 21))
    if t * h * v <= 2**31
]

VERIFY_CASES = [
    dict(
        num_tokens=t,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        contiguous_gate=contiguous_gate,
    )
    for t, h, v in [
        (2, 4, 64),
        (7, 8, 128),
        (1000, 32, 128),
        (2048, 4, 64),
        (8192, 16, 256),
        (5, 3, 40),
        (129, 2, 8),
    ]
    for contiguous_gate in (False, True)
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    contiguous_gate: bool = False,
) -> list[torch.Tensor]:
    """``out_THV`` and ``gate_THV``, laid out as torchtitan's ``Qwen35Attention`` makes them.

    ``out_THV`` is the inner attention output (contiguous); ``gate_THV`` is the
    second half of the ``[T, H, 2V]`` query/gate projection, a strided view,
    or contiguous with ``contiguous_gate``.
    """
    out_THV = torch.randn(num_tokens, num_heads, head_dim, device="cuda", dtype=dtype)
    if contiguous_gate:
        gate_THV = torch.randn_like(out_THV)
    else:
        xq_gate_THC = torch.randn(
            num_tokens, num_heads, 2 * head_dim, device="cuda", dtype=dtype
        )
        _, gate_THV = xq_gate_THC.chunk(2, dim=-1)
    return [out_THV.requires_grad_(True), gate_THV.detach().requires_grad_(True)]
