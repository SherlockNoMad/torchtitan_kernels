# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import math

import torch
from torch._inductor import config as inductor_config

from torchtitan_kernels.interfaces.cross_entropy_loss import (
    Backend,
    get_numerics,
    IGNORE_INDEX,
    MODEL_DIMS,
    native_cross_entropy_loss,
)

REFERENCE = native_cross_entropy_loss
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# strict_pointwise makes Inductor compute as CUDA eager does (accurate exp and
# log); its reductions still sum in their own order.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Models whose LM head returns fp32 logits; the others return bf16 (as in the
# op's tests).
FP32_LOGITS = {"Muse Glimmer 30B", "Muse Spark 816B-A42B", "Inkling2 2-small"}


def logits_dtype(model: str) -> torch.dtype:
    return torch.float32 if model in FP32_LOGITS else torch.bfloat16


# Both dims are symbolic: per logits dtype, one specialization covers every
# token count and vocab up to 2^31 - 1 logits (8k tokens at every vocab), and
# one compiled past 2^31 logits (int64 indexing) covers the rest; labels_T and
# the loss stay far below 2^31 elements, so their int32 guards always hold.
# Two compile-time facts about V, each also a runtime guard, make the forward
# 2x faster or more:
# - V >= unroll_reductions_threshold (SPECIALIZATION_MIN_SIZES): only then does
#   Inductor compute each row's max and sum of exponentials in one pass over
#   the logits (online softmax); otherwise it reads them twice.
# - V a multiple of 16 (SPECIALIZATION_MULTIPLE_OF): Triton then knows each row
#   of the logits starts aligned and the row mask is constant over 16
#   elements, and loads 16 bytes at a time instead of one element.
# Every model's vocab is a multiple of 16 but Inkling2's (200058), which gets
# its own pair with V pinned: with V symbolic and no divisibility, its rows
# load one element at a time (1.4-1.7x torch.compile's forward time, which
# knows V). Other vocabs run the "any_vocab" ones; vocabs below the minimum
# run the "small_vocab" ones (they reach 2^31 logits only past 300M tokens).
# Sizes are the hints Inductor picks the reductions' launch configs for.
_MIN_VOCAB = inductor_config.unroll_reductions_threshold
_INKLING2_VOCAB = 200058


def _int64_num_tokens(vocab_size: int) -> int:
    """The smallest power-of-2 token count with at least 2^31 logits."""
    return 2 ** math.ceil(math.log2(2**31 / vocab_size))


SPECIALIZATIONS = {}
SPECIALIZATION_MIN_SIZES = {}
SPECIALIZATION_MULTIPLE_OF = {}
for _dtype, _name, _vocab, _any_vocab in [
    (torch.bfloat16, "bf16", 128256, 50257),
    (torch.float32, "fp32", 202048, 50257),
]:
    for _spec, _t, _v in [
        (_name, 4096, _vocab),
        (f"{_name}_int64_indexing", _int64_num_tokens(_vocab), _vocab),
        (f"{_name}_any_vocab", 4096, _any_vocab),
        (
            f"{_name}_any_vocab_int64_indexing",
            _int64_num_tokens(_any_vocab),
            _any_vocab,
        ),
    ]:
        SPECIALIZATIONS[_spec] = dict(num_tokens=_t, vocab_size=_v, dtype=_dtype)
        SPECIALIZATION_MIN_SIZES[_spec] = {(0, 1): _MIN_VOCAB}
        if "any_vocab" not in _spec:
            SPECIALIZATION_MULTIPLE_OF[_spec] = {(0, 1): 16}
    SPECIALIZATIONS[f"{_name}_small_vocab"] = dict(
        num_tokens=4096, vocab_size=4, dtype=_dtype
    )
for _spec, _t in [
    (f"fp32_vocab_{_INKLING2_VOCAB}", 4096),
    (
        f"fp32_vocab_{_INKLING2_VOCAB}_int64_indexing",
        _int64_num_tokens(_INKLING2_VOCAB),
    ),
]:
    SPECIALIZATIONS[_spec] = dict(
        num_tokens=_t, vocab_size=_INKLING2_VOCAB, dtype=torch.float32
    )
# Pin pred_TV's V.
SPECIALIZATION_STATIC_DIMS = {
    spec: ((0, 1),) for spec in SPECIALIZATIONS if spec.startswith("fp32_vocab_")
}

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
        (16384, 140000, torch.bfloat16),
        (12000, 202048, torch.float32),
    ]
]


def make_primals(
    *, num_tokens: int, vocab_size: int, dtype: torch.dtype
) -> list[torch.Tensor]:
    """``pred_TV`` and ``labels_T`` as ``tests/test_cross_entropy_loss.py``
    makes them: logits of standard deviation 4, and target ids in range with
    about one in eight ignored (padding, masked), the first token labeled and
    the last ignored."""
    pred_TV = (
        torch.randn(num_tokens, vocab_size, device="cuda", dtype=dtype)
        .mul_(4)
        .requires_grad_(True)
    )
    labels_T = torch.randint(vocab_size, (num_tokens,), device="cuda")
    ignored_T = torch.rand(num_tokens, device="cuda") < 1 / 8
    ignored_T[0], ignored_T[-1] = False, True
    return [pred_TV, labels_T.masked_fill(ignored_T, IGNORE_INDEX)]
