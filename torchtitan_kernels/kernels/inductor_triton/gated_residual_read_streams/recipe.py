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
# mean over the 4 streams adds them in order, as eager does. No
# triton.prefer_nd_tiling: it tiles the two input gradients differently
# ([4T, D] for x_norm's through the broadcast tangent, [T, 4D] for the read
# logits'), which keeps Inductor from fusing them, so the backward would read
# the logits twice and compute every sigmoid twice. Tiled 1D, as
# torch.compile does by default, one backward kernel writes both gradients.
INDUCTOR_CONFIG = {"strict_pointwise": True}

# num_streams, passed positionally, is 4 in every flavor.
NUM_STREAMS = 4

# One specialization per model D, compiled with the channel dims static
# (constant index math; 4x faster than all-symbolic in a probe), and one with
# every dim symbolic for any other D, compiled at a D no model uses so that
# its own inputs reach it. Int64-indexed copies of the per-D ones cover
# inputs of 2^31 elements or more, compiled where the inputs reach it; their
# kernels index everything in int64, so they also cover outputs past 2^31
# (1M tokens). (The brief's rule, compile where the smallest tensor reaches
# 2^31, means 16 GiB inputs: that compile case ran generate's checks out of
# memory on a shared GPU.) Sizes are the hints Inductor picks launch configs
# for.
_MODEL_D = sorted({dims["D"] for dims in MODEL_DIMS.values()})
SPECIALIZATIONS = {
    **{f"bf16_{d}": dict(num_tokens=4096, dim=d) for d in _MODEL_D},
    "bf16": dict(num_tokens=4096, dim=64),
    **{f"bf16_{d}_int64_indexing": dict(num_tokens=2**18, dim=d) for d in _MODEL_D},
}
# Pin both inputs' channel dim.
SPECIALIZATION_STATIC_DIMS = {
    name: ((0, 1), (1, 1)) for name in SPECIALIZATIONS if name != "bf16"
}

# Every model's D at 4k to 256k tokens, up to 2^31 elements.
TUNE_CASES = [
    dict(num_tokens=t, dim=d)
    for d in sorted({dims["D"] for dims in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * NUM_STREAMS * d <= 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, dim=d)
    for t, d in [(2, 2), (7, 3), (129, 2560), (1000, 2048), (4096, 2560), (5, 40)]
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
