# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.ple_conv import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_ple_conv,
)

REFERENCE = native_ple_conv
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does (fp32
# taps, bf16 rounding before silu). Inductor keeps its bounds checks on the
# gathered rows (assert_indirect_indexing), as eager indexing does. 2D tiles
# for the forward's gather.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Sums over many elements run as ATen's sum, as native autograd's do
# (generate's ATEN_REDUCTIONS): Inductor writes the summand in one fused
# kernel and the wrapper sums it with aten.sum, which adds in native's order
# at every size. Sums Inductor unrolls (static, at most 8 elements) stay
# Inductor's.
ATEN_REDUCTIONS = (torch.ops.aten.sum.dim_IntList, torch.ops.aten.sum.default)

# The n-gram size, PLE's dilation in every model.
_SCALARS = {"dilation": 3}

# W sets a Python loop over the taps.
STATIC_DIMS = [(3, 2)]

_MODEL_SHAPES = sorted({(d["C"], d["W"]) for d in MODEL_DIMS.values()})


def _case(num_tokens: int, channels: int, width: int = 4) -> dict:
    return dict(num_tokens=num_tokens, channels=channels, width=width, scalars=_SCALARS)


# One layout (every tensor contiguous), T symbolic. Each model's C is pinned
# (C of gated_TC, normed_TC and conv_weight_C1W), as torch.compile's is: at
# C = 10240 the backward then sums the weight gradient over all of T in one
# reduction that also computes the silu gradient and the per-tap scatter, as
# torch.compile does; compiled with C symbolic, the scatter stayed in its own
# kernel and read the inputs again (up to 1.5x torch.compile's time). At
# C = 8192 Inductor splits the sum over T, as torch.compile does.
# bf16_any_channels runs other C. The pinned ones have int64-indexed copies
# for [T, C] tensors of 2^31 elements or more, compiled just past it. Each
# compiles past the ~64k-token hint from which Inductor splits the
# document-start scan across programs (exact at any size: an integer max).
_MODEL_CHANNELS = sorted({d["C"] for d in MODEL_DIMS.values()})
SPECIALIZATIONS = {
    **{f"bf16_c{c}": _case(2**16, c) for c in _MODEL_CHANNELS},
    "bf16_any_channels": _case(2**16, 6144),
    **{
        f"bf16_c{c}_int64_indexing": _case(-(-(2**31) // c), c) for c in _MODEL_CHANNELS
    },
}
SPECIALIZATION_STATIC_DIMS = {
    name: [(0, 1), (1, 1), (3, 0)]
    for name in SPECIALIZATIONS
    if name != "bf16_any_channels"
}

# Every model's shape at 4k to 256k tokens, up to 2^31 elements per [T, C]
# tensor.
TUNE_CASES = [
    _case(2**i, c, w)
    for c, w in _MODEL_SHAPES
    for i in range(12, 19)
    if 2**i * c <= 2**31
]

# Token counts and channel counts other than the specializations' hints.
VERIFY_CASES = [
    _case(t, c)
    for t, c in ((2, 8), (3, 8), (129, 40), (1000, 10240), (4096, 8192), (50000, 10240))
]


def make_primals(*, num_tokens: int, channels: int, width: int) -> list:
    """``gated_TC``, ``normed_TC``, ``document_positions_T``,
    ``conv_weight_C1W``.

    Documents of 1 to 2048 tokens; the first continues from the previous
    microbatch (its positions don't start at 0). All but the positions take a
    gradient.
    """
    kw = dict(device="cuda", dtype=torch.bfloat16)
    ikw = dict(device="cuda", dtype=torch.int64)
    gated_TC = torch.randn(num_tokens, channels, **kw).requires_grad_(True)
    normed_TC = torch.randn(num_tokens, channels, **kw).requires_grad_(True)
    ends = torch.randint(1, 2049, (num_tokens,), **ikw).cumsum(0)
    ends = ends[ends < num_tokens]
    starts_T = torch.zeros(num_tokens, **ikw)
    starts_T[ends] = ends
    starts_T = starts_T.cummax(0).values
    document_positions_T = torch.arange(num_tokens, **ikw) - starts_T
    document_positions_T[starts_T == 0] += 5
    conv_weight_C1W = 0.5 * torch.randn(channels, 1, width, **kw)
    return [gated_TC, normed_TC, document_positions_T, conv_weight_C1W.requires_grad_()]
