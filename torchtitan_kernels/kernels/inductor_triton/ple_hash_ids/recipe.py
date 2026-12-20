# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""How ``torchtitan_kernels.kernels.inductor_triton.generate`` generates this kernel."""

import torch

from torchtitan_kernels.interfaces.ple_hash_ids import Backend, get_numerics, MODEL_DIMS


def _reference(
    input_ids_T: torch.Tensor,
    document_positions_T: torch.Tensor,
    multipliers_G: torch.Tensor,
    head_vocab_sizes_N: torch.Tensor,
    head_offsets_N: torch.Tensor,
    *,
    eos_token_id: int,
) -> torch.Tensor:
    """``native_ple_hash_ids`` with its two history-start scans as one.

    Native takes the larger of two running maxima at token t: the last
    k <= t that starts a document (``document_positions_T[k] == 0``), and
    the shifted EOS scan, the last k <= t whose previous token ``k - 1`` is
    EOS. Both scan the same index k with 0 elsewhere, and a running max of
    elementwise maxima is the elementwise max of running maxima, so one
    scan over "k starts a document or follows an EOS" gives the same
    integers. Inductor compiles native's scans as two scan kernels, and
    this one as one.
    """
    input_ids_T = input_ids_T.long()
    indices_T = torch.arange(input_ids_T.numel(), device=input_ids_T.device)
    follows_eos_T = (indices_T > 0) & (
        input_ids_T[(indices_T - 1).clamp_min(0)] == eos_token_id
    )
    starts_T = (
        torch.where((document_positions_T == 0) | follows_eos_T, indices_T, 0)
        .cummax(0)
        .values
    )
    ngram_size = multipliers_G.shape[0]
    heads_per_ngram = head_vocab_sizes_N.shape[0] // (ngram_size - 1)
    shifted_T: list[torch.Tensor] = []
    for shift in range(ngram_size):
        source_T = indices_T - shift
        shifted_T.append(
            torch.where(
                source_T >= starts_T,
                input_ids_T[source_T.clamp_min(0)],
                eos_token_id,
            )
        )
    hashes_TM = []
    mixed_T = shifted_T[0] * multipliers_G[0]
    for position in range(1, ngram_size):
        mixed_T = torch.bitwise_xor(
            mixed_T, shifted_T[position] * multipliers_G[position]
        )
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        hashes_TM.append(
            mixed_T.unsqueeze(-1).remainder(head_vocab_sizes_N[begin:end])
            + head_offsets_N[begin:end]
        )
    return torch.cat(hashes_TM, -1)


# generate checks the kernels bitwise with it at VERIFY_CASES; the tests
# check them bitwise with native_ple_hash_ids.
REFERENCE = _reference
NUMERICS = get_numerics(Backend.INDUCTOR_TRITON.value)

# Integer ops only, so strict_pointwise changes nothing; kept as for every
# recipe. No triton.prefer_nd_tiling: it tiles the (T, N) hash kernel in 2D,
# 11-18% slower at every model case (T = 4k to 256k). The gathers
# input_ids_T[clamp_min(arange(T) - shift, 0)] are in bounds by construction,
# but with T symbolic Inductor can't prove it and checks each index with a
# device assert, which also makes Triton compile the kernel in debug mode;
# torch.compile's static-shape kernels have none. assert_indirect_indexing
# drops those checks.
INDUCTOR_CONFIG = {"strict_pointwise": True, "assert_indirect_indexing": False}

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


# One layout, one specialization. The output, the largest tensor, spans N T
# elements (2^24 at 1M tokens), so int32 indexing covers every model.
# Compiled at 256k tokens, Inductor splits the history-start scan across
# programs (decoupled lookback), exact at any size (integer max): ~20x faster
# than one serial program at 1M tokens (1.3 ms per scan). It is also as fast
# as the one-program scan Inductor picks at a 4096-token hint, or faster, at
# every size measured (2 to 16384 tokens; 15.5 against 17.2 us at 4096), so
# no small-T specialization. T is symbolic, so T >= 2.
SPECIALIZATIONS = {"int64": _case(2**18)}

TUNE_CASES = [_case(2**i, g, n) for g, n in _MODEL_SHAPES for i in range(12, 19)]

VERIFY_CASES = [_case(t) for t in (2, 3, 7, 129, 1000, 4096, 50000, 2**20)]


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
