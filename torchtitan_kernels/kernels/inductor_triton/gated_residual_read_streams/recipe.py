# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.gated_residual_read_streams import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_gated_residual_read_streams,
)

REFERENCE = native_gated_residual_read_streams
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does; the
# DECOMPOSITIONS below compute the mean over the 4 streams and the sigmoid
# backward as ATen does. No triton.prefer_nd_tiling: it tiles the two input
# gradients differently ([4T, D] for x_norm's through the broadcast tangent,
# [T, 4D] for the read logits'), which keeps Inductor from fusing them, so the
# backward would read the logits twice and compute every sigmoid twice. Tiled
# 1D, as torch.compile does by default, one backward kernel writes both
# gradients.
# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width).
INDUCTOR_CONFIG = {"strict_pointwise": True, "avoid_32bit_indexing_guards": True}

# num_streams, passed positionally, is 4 in every flavor.
NUM_STREAMS = 4


def _mean_streams_in_aten_order(
    x: torch.Tensor, dim: list[int], keepdim: bool = False, *, dtype=None
):
    """``aten.mean`` over the streams of the bf16 ``[T, S, D]`` products as
    ATen's CUDA reduction computes it: each stream's fp32 accumulator starts
    at +0, they combine in stream order, and the sum is multiplied by the
    factor 1 / S (0.25), then rounded to bf16 once.

    Inductor unrolls its own mean over 4 values as ``p_0 + p_1 + p_2 + p_3``,
    with no +0, so the mean of four -0 products (x = -0, or a sigmoid of 0
    times x < 0) is -0 where native's is +0. Adding +0 first changes only
    that case (any other zero sum is already +0), so this adds the streams in
    order and maps a zero sum to +0: a select, as Inductor may drop an
    ``x + 0``. (A multiply by 0.25 rounds as Inductor's division by 4.)
    """
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 3
        or dtype is not None
        or [d % 3 for d in dim] != [1]
    ):
        return NotImplemented
    num_streams = x.shape[1]
    if not isinstance(num_streams, int):
        raise ValueError("the mean over the streams needs a static stream count")
    sum_TD = x[:, 0].float()
    for stream in range(1, num_streams):
        sum_TD = sum_TD + x[:, stream].float()
    sum_TD = torch.where(sum_TD == 0, 0.0, sum_TD)
    out_TD = (sum_TD * (1.0 / num_streams)).to(x.dtype)
    return out_TD.unsqueeze(1) if keepdim else out_TD


def _sigmoid_backward_in_aten_order(grad: torch.Tensor, y: torch.Tensor):
    """``aten.sigmoid_backward`` as ATen's CUDA kernel computes it, in fp32 and
    rounded once: ``(grad * (1 - y)) * y``. Inductor's decomposition (and
    generate's, which follows eager for fp32 only) computes bf16 as
    ``grad * (y * (1 - y))``, which rounds differently where the logit
    gradient is subnormal (2e-4 of the gradients of logits near -15)."""
    if y.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return NotImplemented
    grad_f, y_f = grad.float(), y.float()
    return (grad_f * (1 - y_f) * y_f).to(grad.dtype)


DECOMPOSITIONS = {
    torch.ops.aten.mean.dim: _mean_streams_in_aten_order,
    torch.ops.aten.sigmoid_backward.default: _sigmoid_backward_in_aten_order,
}

# One specialization per model D, compiled with the channel dims static
# (constant index math; 4x faster than all-symbolic in a probe); the interface
# runs native on any other D. Indexing is int64, so each runs every token
# count, past 2^31 elements included. Sizes are the hints Inductor picks launch
# configs for.
_MODEL_D = sorted({dims["D"] for dims in MODEL_DIMS.values()})
SPECIALIZATIONS = {f"bf16_{d}": dict(num_tokens=4096, dim=d) for d in _MODEL_D}
# Pin both inputs' channel dim.
SPECIALIZATION_STATIC_DIMS = {name: ((0, 1), (1, 1)) for name in SPECIALIZATIONS}

# Every model's D at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    dict(num_tokens=t, dim=d)
    for d in sorted({dims["D"] for dims in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * NUM_STREAMS * d <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, dim=d)
    for t, d in [(2, 2048), (7, 2560), (129, 2560), (1000, 2048), (4096, 2560)]
]


def make_primals(*, num_tokens: int, dim: int) -> list[torch.Tensor | int]:
    """``read_logits_TC`` and ``x_norm_TC``, bf16 ``[T, S * D]`` contiguous
    (the up projection's output and the normalized streams), and
    ``num_streams``."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    channels = NUM_STREAMS * dim
    read_logits_TC = torch.randn(num_tokens, channels, **kw)
    x_norm_TC = torch.randn(num_tokens, channels, **kw)
    return [
        read_logits_TC.requires_grad_(True),
        x_norm_TC.requires_grad_(True),
        NUM_STREAMS,
    ]
