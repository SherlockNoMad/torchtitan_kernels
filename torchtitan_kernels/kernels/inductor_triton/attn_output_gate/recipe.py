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
# rounding between ops, accurate exp and division), and DECOMPOSITIONS below
# computes the sigmoid backward in ATen's order.
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}


def _sigmoid_backward_in_aten_order(grad: torch.Tensor, y: torch.Tensor):
    """``aten.sigmoid_backward`` as ATen's CUDA kernel computes it, in fp32 and
    rounded once: ``(grad * (1 - y)) * y``. Inductor's decomposition (and
    generate's, which follows eager for fp32 only) computes bf16 as
    ``grad * (y * (1 - y))``, which rounds differently where the gate
    gradient is subnormal (2.5e-4 to 2.7e-4 of the gradients of logits near
    -15 with tiny output gradients)."""
    if y.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return NotImplemented
    grad_f, y_f = grad.float(), y.float()
    return (grad_f * (1 - y_f) * y_f).to(grad.dtype)


DECOMPOSITIONS = {
    torch.ops.aten.sigmoid_backward.default: _sigmoid_backward_in_aten_order,
}

# Input layouts torchtitan's attentions produce (see make_primals).
LAYOUTS = ("packed", "qsa")

# Every dim is symbolic and indexing is int64, so one specialization per
# layout covers every token count, head count, head dim and gate head stride.
# Its sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "bf16": dict(
        num_tokens=4096,
        num_heads=16,
        head_dim=256,
        dtype=torch.bfloat16,
        layout="packed",
    ),
    # At a head count no model's qsa specialization below takes.
    "bf16_qsa": dict(
        num_tokens=4096,
        num_heads=8,
        head_dim=256,
        dtype=torch.bfloat16,
        layout="qsa",
    ),
}

# The qsa layout's head count compiled as a constant for each model that runs
# it (Qwen4-MoE: 16, Qwen3.8 Flash Next: 24): with it symbolic, the kernels
# split each row index into token and head by an int64 division by the head
# count, 15% slower forward at 64k tokens and more.
_QSA_HEADS = (16, 24)
for _h in _QSA_HEADS:
    SPECIALIZATIONS[f"bf16_qsa_h{_h}"] = dict(
        num_tokens=4096, num_heads=_h, head_dim=256, dtype=torch.bfloat16, layout="qsa"
    )
# out_THV's and gate_THV's H.
SPECIALIZATION_STATIC_DIMS = {f"bf16_qsa_h{h}": [(0, 1), (1, 1)] for h in _QSA_HEADS}

# Shapes the launch configs are tuned at: every model's head shape, in every
# layout, at 4k to 256k tokens, up to 2^31 elements.
# TODO: add 512k and 1M tokens.
TUNE_CASES = [
    dict(
        num_tokens=t,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        layout=layout,
    )
    for h, v in sorted({(d["H"], d["V"]) for d in MODEL_DIMS.values()})
    for layout in LAYOUTS
    for t in (2**i for i in range(12, 19))
    if t * h * v <= 2**31
]

VERIFY_CASES = [
    dict(
        num_tokens=t,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        layout=layout,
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
    for layout in LAYOUTS
]


def make_primals(
    *,
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    layout: str,
) -> list[torch.Tensor]:
    """``out_THV`` and ``gate_THV`` in one of ``LAYOUTS``.

    - ``packed``: ``out_THV`` contiguous; ``gate_THV`` the second half of the
      ``[T, H, 2V]`` query/gate projection, a strided view (torchtitan's
      ``Qwen35Attention``).
    - ``qsa``: ``out_THV`` head-major, a ``[H, T, V]`` attention output
      transposed; ``gate_THV`` contiguous (Qwen3.8 Flash Next, Qwen4-MoE).
    """
    kw = dict(device="cuda", dtype=dtype)
    if layout == "qsa":
        out_THV = torch.randn(num_heads, num_tokens, head_dim, **kw).transpose(0, 1)
    else:
        out_THV = torch.randn(num_tokens, num_heads, head_dim, **kw)
    if layout == "packed":
        xq_gate_THC = torch.randn(num_tokens, num_heads, 2 * head_dim, **kw)
        _, gate_THV = xq_gate_THC.chunk(2, dim=-1)
    else:
        gate_THV = torch.randn(num_tokens, num_heads, head_dim, **kw)
    # detach: views (of the projection, or transposed) become leaves.
    return [t.detach().requires_grad_(True) for t in (out_THV, gate_THV)]
