# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.attn_output_gate_flat import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_attn_output_gate_flat,
)

REFERENCE = native_attn_output_gate_flat
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (bf16
# rounding between ops, accurate exp and division), and DECOMPOSITIONS below
# computes the sigmoid backward in ATen's order.
# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width).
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

# out_THV layouts torchtitan's attentions produce (see make_primals).
LAYOUTS = ("token_major", "head_major")

# Per layout, one specialization with every model's head shape (H = 96,
# V = 128) static and T symbolic, and one with every dim symbolic for head
# shapes no model uses, compiled at one of them. Indexing is int64, so each
# runs every token count. With V symbolic, the head-major out_THV's address
# divides each feature index by V at run time, which ran at 1.09-1.13x
# torch.compile's time; with V static it is a shift.
_MODEL_SHAPES = sorted({(d["H"], d["V"]) for d in MODEL_DIMS.values()})
_UNUSED_SHAPE = (40, 96)
SPECIALIZATIONS = {
    **{
        ("bf16" if layout == "token_major" else f"bf16_{layout}")
        + f"_h{h}_v{v}": dict(
            num_tokens=4096,
            num_heads=h,
            head_dim=v,
            dtype=torch.bfloat16,
            layout=layout,
        )
        for h, v in _MODEL_SHAPES
        for layout in LAYOUTS
    },
    **{
        ("bf16" if layout == "token_major" else f"bf16_{layout}"): dict(
            num_tokens=4096,
            num_heads=_UNUSED_SHAPE[0],
            head_dim=_UNUSED_SHAPE[1],
            dtype=torch.bfloat16,
            layout=layout,
        )
        for layout in LAYOUTS
    },
}
# out_THV's H and V, gate_TD's H * V.
SPECIALIZATION_STATIC_DIMS = {
    name: [(0, 1), (0, 2), (1, 1)]
    for name in SPECIALIZATIONS
    if name not in ("bf16", "bf16_head_major")
}

# Shapes the launch configs are tuned at: every model's head shape, and the
# symbolic specializations' (which no model uses), in every layout, at 4k to
# 256k tokens up to 2^31 elements (tuning holds copies of every launch's
# arguments and outputs), and just over 2^31 elements, where the int64 index
# math must still be fast.
# TODO: add 256k tokens and up.
TUNE_CASES = [
    dict(
        num_tokens=t,
        num_heads=h,
        head_dim=v,
        dtype=torch.bfloat16,
        layout=layout,
    )
    for h, v in [*_MODEL_SHAPES, _UNUSED_SHAPE]
    for layout in LAYOUTS
    for t in [t for t in (2**i for i in range(12, 19)) if t * h * v <= 2**31]
    + [2**31 // (h * v) + 1]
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
        (2, 2, 2),
        (7, 8, 128),
        (129, 3, 40),
        (1000, 96, 128),
        (8192, 96, 128),
        (2048, 4, 64),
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
    """``out_THV`` in one of ``LAYOUTS`` and ``gate_TD``, a contiguous
    ``[T, H * V]`` projection output.

    - ``token_major``: ``out_THV`` contiguous (Kimi K3).
    - ``head_major``: ``out_THV`` a ``[H, T, V]`` attention output transposed
      (Kimi K3.1).
    """
    kw = dict(device="cuda", dtype=dtype)
    if layout == "head_major":
        out_THV = torch.randn(num_heads, num_tokens, head_dim, **kw).transpose(0, 1)
    else:
        out_THV = torch.randn(num_tokens, num_heads, head_dim, **kw)
    gate_TD = torch.randn(num_tokens, num_heads * head_dim, **kw)
    # detach: the transposed view becomes a leaf.
    return [t.detach().requires_grad_(True) for t in (out_THV, gate_TD)]
