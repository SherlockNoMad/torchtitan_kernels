# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import math

import torch
from torch._inductor import config as inductor_config

from torchtitan_kernels.interfaces.cross_entropy_and_logsumexp import (
    Backend,
    get_numerics,
    IGNORE_INDEX,
    MODEL_DIMS,
    native_cross_entropy_and_logsumexp,
)

REFERENCE = native_cross_entropy_and_logsumexp
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor compute as CUDA eager does (accurate exp and
# log); its reductions still sum in their own order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Models whose LM head returns fp32 logits; the others return bf16 (as in the
# op's tests).
FP32_LOGITS = {"Muse Glimmer 30B", "Muse Spark 816B-A42B", "Inkling2 2-small"}


def logits_dtype(model: str) -> torch.dtype:
    return torch.float32 if model in FP32_LOGITS else torch.bfloat16


# T is symbolic everywhere. With V symbolic too, per logits dtype, one
# specialization covers every token count and vocab size up to 2^31 - 1
# logits (8k tokens at every vocab), and one compiled past 2^31 logits (int64
# indexing) covers the rest; labels_T and the outputs stay far below 2^31
# elements, so their int32 guards always hold. Two compile-time facts about
# V, each also a runtime guard:
# - V >= unroll_reductions_threshold (SPECIALIZATION_MIN_SIZES): smaller
#   vocabs run the "small_vocab" ones, compiled at V = 4, whose backward also
#   recomputes each row's max and sum of exponentials (four passes over the
#   logits instead of two; the forward makes two in every specialization).
# - V a multiple of 16 (SPECIALIZATION_MULTIPLE_OF): Triton then knows each row
#   of the logits starts aligned and the row mask is constant over 16
#   elements, so it loads 16 bytes at a time instead of one element.
# Other vocabs of at least 8 run the "any_vocab" ones; vocabs below 8 reach
# 2^31 logits only past 300M tokens.
#
# V pinned (SPECIALIZATION_STATIC_DIMS): the same pair (int32 and int64
# indexing) for each vocab where torch.compile, which knows V, was faster
# than the symbolic specializations:
# - Inkling2's 200058, the one model vocab that isn't a multiple of 16: with
#   V symbolic and no divisibility its rows load one element at a time. Its
#   backward took 1.32-1.39x torch.compile's time at 4k-64k tokens, with the
#   same launch config at 4k.
# - DeepSeek-V3 16B's 102400 (2^12 * 25) and Kimi's 163840 (2^15 * 5): the
#   forward took 1.13-1.31x and 1.08-1.18x torch.compile's time at 4k-64k
#   tokens (1.08x for Kimi at 4k with the same launch config); every other
#   bf16 vocab took 0.98-1.14x.
# A pinned specialization has one symbol fewer, so it runs before the
# symbolic ones wherever it fits. Sizes are the hints Inductor picks the
# reductions' launch configs for.
_MIN_VOCAB = inductor_config.unroll_reductions_threshold


def _int64_num_tokens(vocab_size: int) -> int:
    """The smallest power-of-2 token count with at least 2^31 logits."""
    return 2 ** math.ceil(math.log2(2**31 / vocab_size))


SPECIALIZATIONS = {
    "bf16": dict(num_tokens=4096, vocab_size=128256, dtype=torch.bfloat16),
    "bf16_int64_indexing": dict(
        num_tokens=16384, vocab_size=151936, dtype=torch.bfloat16
    ),
    "bf16_any_vocab": dict(num_tokens=4096, vocab_size=50257, dtype=torch.bfloat16),
    "bf16_any_vocab_int64_indexing": dict(
        num_tokens=65536, vocab_size=50257, dtype=torch.bfloat16
    ),
    "fp32": dict(num_tokens=4096, vocab_size=202048, dtype=torch.float32),
    "fp32_int64_indexing": dict(
        num_tokens=16384, vocab_size=202048, dtype=torch.float32
    ),
    "fp32_any_vocab": dict(num_tokens=4096, vocab_size=50257, dtype=torch.float32),
    "fp32_any_vocab_int64_indexing": dict(
        num_tokens=65536, vocab_size=50257, dtype=torch.float32
    ),
    "bf16_small_vocab": dict(num_tokens=4096, vocab_size=4, dtype=torch.bfloat16),
    "fp32_small_vocab": dict(num_tokens=4096, vocab_size=4, dtype=torch.float32),
}
SPECIALIZATION_MIN_SIZES = {
    spec: {(0, 1): _MIN_VOCAB} for spec in SPECIALIZATIONS if "small" not in spec
}
SPECIALIZATION_MULTIPLE_OF = {
    spec: {(0, 1): 16}
    for spec in SPECIALIZATIONS
    if "any_vocab" not in spec and "small" not in spec
}
_PINNED_VOCABS = [
    (torch.bfloat16, "bf16", 102400),
    (torch.bfloat16, "bf16", 163840),
    (torch.float32, "fp32", 200058),
]
# Pin pred_TV's V.
SPECIALIZATION_STATIC_DIMS = {}
for _dtype, _name, _vocab in _PINNED_VOCABS:
    for _spec, _num_tokens in [
        (f"{_name}_vocab_{_vocab}", 4096),
        (f"{_name}_vocab_{_vocab}_int64_indexing", _int64_num_tokens(_vocab)),
    ]:
        SPECIALIZATIONS[_spec] = dict(
            num_tokens=_num_tokens, vocab_size=_vocab, dtype=_dtype
        )
        SPECIALIZATION_STATIC_DIMS[_spec] = ((0, 1),)

# Every model's vocab and logits dtype at 4k to 256k tokens, up to 2^31 - 1
# logits; the int64-indexed specializations are tuned at their compile cases.
TUNE_CASES = [
    dict(num_tokens=t, vocab_size=v, dtype=dtype)
    for v, dtype in dict.fromkeys(
        (d["V"], logits_dtype(m)) for m, d in MODEL_DIMS.items()
    )
    for t in (2**i for i in range(12, 19))
    if t * v < 2**31
]

VERIFY_CASES = [
    dict(num_tokens=t, vocab_size=v, dtype=dtype)
    for t, v, dtype in [
        (2, 128256, torch.bfloat16),
        (129, 151936, torch.bfloat16),
        (4096, 248320, torch.bfloat16),
        (300, 50257, torch.bfloat16),
        (7, 3, torch.bfloat16),
        (2, 202048, torch.float32),
        (129, 200058, torch.float32),
        (1000, 1000, torch.float32),
        (300, 7, torch.float32),
        (16384, 129280, torch.bfloat16),
        (16384, 248320, torch.bfloat16),
        (12000, 202048, torch.float32),
    ]
]


def make_primals(
    *, num_tokens: int, vocab_size: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``pred_TV`` and ``labels_T`` as the op's tests make them: logits of
    standard deviation 4, and target ids in range with about one in eight
    ignored (padding, masked), the first token labeled and the last ignored."""
    pred_TV = (
        torch.randn(num_tokens, vocab_size, device="cuda", dtype=dtype)
        .mul_(4)
        .requires_grad_(True)
    )
    labels_T = torch.randint(vocab_size, (num_tokens,), device="cuda")
    ignored_T = torch.rand(num_tokens, device="cuda") < 1 / 8
    ignored_T[0], ignored_T[-1] = False, True
    return [pred_TV, labels_T.masked_fill(ignored_T, IGNORE_INDEX)]
