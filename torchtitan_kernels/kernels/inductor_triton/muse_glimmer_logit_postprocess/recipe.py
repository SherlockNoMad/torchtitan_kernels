# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.muse_glimmer_logit_postprocess import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_muse_glimmer_logit_postprocess,
)

REFERENCE = native_muse_glimmer_logit_postprocess
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor round and compute as CUDA eager does.
# avoid_32bit_indexing_guards indexes with int64 wherever a size can't be
# proven to fit in int32, so each specialization runs every size (AGENTS.md,
# index width).
INDUCTOR_CONFIG = {
    "strict_pointwise": True,
    "triton.prefer_nd_tiling": True,
    "avoid_32bit_indexing_guards": True,
}

# Muse Glimmer 30B's lm_head (SoftCappedLinear.Config), the only flavor.
MUSE_GLIMMER_30B_SCALARS = {
    "output_multiplier": 0.19611613513,
    "output_soft_cap_temp": 20.0,
}


def _case(num_tokens: int, vocab_size: int) -> dict:
    return dict(
        num_tokens=num_tokens,
        vocab_size=vocab_size,
        scalars=MUSE_GLIMMER_30B_SCALARS,
    )


# Every dim is symbolic and indexing is int64, so one specialization covers
# every token count and vocab size, past 2^31 elements included (from 10k
# tokens at V = 202048). Its size is the hint Inductor picks launch configs
# for.
SPECIALIZATIONS = {
    "bf16": _case(4096, 202048),
}

# Every model's vocab at 4k to 256k tokens, up to 2^31 elements per tensor:
# tuning holds copies of every launch's arguments and outputs.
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
    """``logits_TV``, the LM head's bf16 ``[T, V]`` output, scaled so that the
    soft cap saturates for the largest."""
    logits_TV = 64 * torch.randn(
        num_tokens, vocab_size, device="cuda", dtype=torch.bfloat16
    )
    return [logits_TV.requires_grad_(True)]
