# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.muse_spark_logit_postprocess import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_muse_spark_logit_postprocess,
)

REFERENCE = native_muse_spark_logit_postprocess
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Muse Spark 816B-A42B's lm_head (MuseSparkLMHead.Config), the only flavor.
MUSE_SPARK_816B_SCALARS = {
    "output_multiplier": 0.17677669529663687,
    "output_soft_cap_temp": 20.0,
}


def _case(num_tokens: int, vocab_size: int) -> dict:
    return dict(
        num_tokens=num_tokens,
        vocab_size=vocab_size,
        scalars=MUSE_SPARK_816B_SCALARS,
    )


# Every dim is symbolic, so one specialization covers every token count and
# vocab shard whose [T, V] tensors span up to 2^31 - 1 elements (10k tokens
# at V = 202048, 85k at the TP8 shard), and one compiled past 2^31 (int64
# indexing) covers the rest, compiled at the fewest tokens past 2^31 (its
# fp32 tensors take 8.6 GB each, and tuning holds copies of them). Their
# sizes are the hints Inductor picks launch configs for.
SPECIALIZATIONS = {
    "fp32": _case(4096, 202048),
    "fp32_int64_indexing": _case(2**31 // 202048 + 1, 202048),
}

# Every model's vocab shard at 4k to 256k tokens, up to 2^31 elements per
# tensor: tuning holds copies of every launch's arguments and outputs.
# generate also tunes fp32_int64_indexing at its own case.
TUNE_CASES = [
    _case(t, v)
    for v in sorted({d["V"] for d in MODEL_DIMS.values()})
    for t in (2**i for i in range(12, 19))
    if t * v <= 2**31
]

# Token counts and vocab sizes other than the models', down to 2 x 2.
VERIFY_CASES = [
    _case(t, v)
    for t, v in [
        (2, 2),
        (7, 128),
        (5, 40),
        (3, 1000),
        (2, 202048),
        (129, 202048),
        (129, 50512),
        (1000, 4096),
    ]
]


def make_primals(*, num_tokens: int, vocab_size: int) -> list[torch.Tensor]:
    """``logits_TV``, the LM head's fp32 ``[T, V]`` output, scaled so that the
    soft cap saturates for the largest."""
    logits_TV = 64 * torch.randn(num_tokens, vocab_size, device="cuda")
    return [logits_TV.requires_grad_(True)]
