# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.ple_hash_ids import (
    Backend,
    get_numerics,
    MODEL_DIMS,
    native_ple_hash_ids,
)

REFERENCE = native_ple_hash_ids
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# Integer ops only, so strict_pointwise changes nothing; kept as for every
# recipe.
INDUCTOR_CONFIG = {"strict_pointwise": True, "triton.prefer_nd_tiling": True}

# Both flavors' tokenizer.
VOCAB_SIZE = 248320
EOS_TOKEN_ID = 248044
_SCALARS = {"eos_token_id": EOS_TOKEN_ID}

# G and N set Python loops (G n-gram positions, N // (G - 1) heads each).
STATIC_DIMS = [(2, 0), (3, 0), (4, 0)]

_MODEL_SHAPES = sorted({(d["G"], d["N"]) for d in MODEL_DIMS.values()})


def _case(num_tokens: int, ngram_size: int = 3, num_heads: int = 16) -> dict:
    return dict(
        num_tokens=num_tokens,
        ngram_size=ngram_size,
        num_heads=num_heads,
        scalars=_SCALARS,
    )


# One layout. The output, the largest tensor, spans N T elements (2^24 at 1M
# tokens), so int32 indexing covers every model. Inductor decides from the
# compile hint whether to split the two scans over the tokens (document
# starts, last EOS) across programs; both are exact at any size (integer max).
# - "int64", compiled at 256k tokens, splits them: ~20x faster than one
#   serial program at 1M tokens (1.3 ms per scan), and 34 us against
#   torch.compile's 59 at 16k. It runs from _SPLIT_MIN_TOKENS
#   (SPECIALIZATION_MIN_SIZES), so it is listed first.
# - "int64_under_8k", compiled at 4096 tokens, scans in one program, as
#   torch.compile does there: the split scans' decoupled lookback over one
#   block took 30.5 us at 4096 tokens against torch.compile's 21.6.
# _SPLIT_MIN_TOKENS sits between those two measured points.
# T is symbolic, so T - 1 (the shifted EOS scan) is >= 2: T >= 3.
_SPLIT_MIN_TOKENS = 2**13
SPECIALIZATIONS = {
    "int64": _case(2**18),
    "int64_under_8k": _case(2**12),
}
SPECIALIZATION_MIN_SIZES = {"int64": {(0, 0): _SPLIT_MIN_TOKENS}}

TUNE_CASES = [_case(2**i, g, n) for g, n in _MODEL_SHAPES for i in range(12, 19)]

VERIFY_CASES = [_case(t) for t in (3, 7, 129, 1000, 4096, 50000, 2**20)]


def make_primals(*, num_tokens: int, ngram_size: int, num_heads: int) -> list:
    """``input_ids_T``, ``document_positions_T``, ``multipliers_G``,
    ``head_vocab_sizes_N``, ``head_offsets_N``, as the op's tests make them.

    Documents of 1 to 2048 tokens; the first continues from the previous
    microbatch (its positions don't start at 0); 2% of the ids are EOS.
    """
    kw = dict(device="cuda", dtype=torch.int64)
    input_ids_T = torch.randint(0, VOCAB_SIZE, (num_tokens,), **kw)
    input_ids_T[torch.rand(num_tokens, device="cuda") < 0.02] = EOS_TOKEN_ID
    ends = torch.randint(1, 2049, (num_tokens,), **kw).cumsum(0)
    ends = ends[ends < num_tokens]
    starts_T = torch.zeros(num_tokens, **kw)
    starts_T[ends] = ends
    starts_T = starts_T.cummax(0).values
    document_positions_T = torch.arange(num_tokens, **kw) - starts_T
    document_positions_T[starts_T == 0] += 5
    half_bound = ((1 << 63) - 1) // VOCAB_SIZE // 2
    multipliers_G = 2 * torch.randint(0, half_bound, (ngram_size,), **kw) + 1
    head_vocab_sizes_N = torch.randint(10_000_000, 20_000_000, (num_heads,), **kw)
    head_offsets_N = head_vocab_sizes_N.cumsum(0) - head_vocab_sizes_N
    return [
        input_ids_T,
        document_positions_T,
        multipliers_G,
        head_vocab_sizes_N,
        head_offsets_N,
    ]
