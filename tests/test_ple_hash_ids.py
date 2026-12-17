# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.ple_hash_ids``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import ple_hash_ids as op
from torchtitan_kernels.kernels.inductor_triton.ple_hash_ids import REGION

# Both flavors' tokenizer.
VOCAB_SIZE = 248320
EOS_TOKEN_ID = 248044

# (num_tokens, dims): every model's dims at a few token counts. inductor_triton
# needs 3 or more, and runs 8192 or more on another specialization (split
# scans), so the 16384-token case's batch splits cross that boundary.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (16384, 4096, 129, 3)]


class _CallMethod(torch.nn.Module):
    """Runs ``method(module, ...)``, so ``functional_call`` can swap the module's tensors."""

    def __init__(self, module, method):
        super().__init__()
        self.module = module
        self.method = method

    def forward(self, *args, **kwargs):
        return self.method(self.module, *args, **kwargs)


class TestPleHashIds(OpContract, unittest.TestCase):
    OP = staticmethod(op.ple_hash_ids)
    NATIVE = staticmethod(op.native_ple_hash_ids)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (2, 3, 4)  # the module's buffers

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        ngram_size, num_heads = dims["G"], dims["N"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.int64)
        input_ids_T = torch.randint(0, VOCAB_SIZE, (num_tokens,), **kw)
        input_ids_T[torch.rand(num_tokens, device="cuda") < 0.02] = EOS_TOKEN_ID
        # Packed documents of random lengths; the last may be padding, which
        # also starts at position 0.
        lengths = []
        while sum(lengths) < num_tokens:
            longest = min(num_tokens - sum(lengths), max(1, num_tokens // 3))
            lengths.append(int(torch.randint(1, longest + 1, ())))
        document_positions_T = torch.cat([torch.arange(n, **kw) for n in lengths])
        # torchtitan's multipliers are odd and below 2^63 / vocab, so that
        # id * multiplier never overflows; head sizes are ~1e7 or ~2e7 primes.
        half_bound = ((1 << 63) - 1) // VOCAB_SIZE // 2
        multipliers_G = 2 * torch.randint(0, half_bound, (ngram_size,), **kw) + 1
        head_vocab_sizes_N = torch.randint(10_000_000, 20_000_000, (num_heads,), **kw)
        head_offsets_N = head_vocab_sizes_N.cumsum(0) - head_vocab_sizes_N
        primals = [
            input_ids_T,
            document_positions_T,
            multipliers_G,
            head_vocab_sizes_N,
            head_offsets_N,
        ]
        return primals, [None]  # integer ids: no gradient

    def unsupported_inputs(self, backend):
        primals, _ = self.make_inputs((2, CASES[0][1]))
        return [primals]

    def scalars(self, case):
        return {"eos_token_id": EOS_TOKEN_ID}

    def batch_splits(self, primals):
        # A token's ids depend on its document's earlier tokens: split at
        # document starts (3 tokens or more, for inductor_triton).
        document_positions_T = primals[1]
        starts = (document_positions_T == 0).nonzero().flatten().tolist()
        return [k for k in starts if 3 <= k < len(document_positions_T)]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.embedding import (
            NGramEmbedding,
            NGramTable,
        )

        hash_ids = inspect.unwrap(NGramEmbedding.hash_ids)

        def reference(
            input_ids_T,
            document_positions_T,
            multipliers_G,
            head_vocab_sizes_N,
            head_offsets_N,
            *,
            eos_token_id,
        ):
            ngram_size, num_heads = multipliers_G.shape[0], head_vocab_sizes_N.shape[0]
            with torch.device("cuda"):
                # hash_ids reads the config and the buffers, not the table.
                embedding = NGramEmbedding.Config(
                    ngram_size=ngram_size,
                    heads_per_ngram=num_heads // (ngram_size - 1),
                    vocab_size=VOCAB_SIZE,
                    head_vocab_sizes=(1,) * num_heads,
                    ngram_embedding=NGramTable.Config(
                        num_embeddings=1, embedding_dim=1
                    ),
                    eos_token_id=eos_token_id,
                    split_ngram_parts=1,
                ).build()
            buffers = {
                "module.layer_multipliers": multipliers_G,
                "module.ngram_heads_vocab_sizes": head_vocab_sizes_N,
                "module.ngram_heads_offsets": head_offsets_N,
            }
            return torch.func.functional_call(
                _CallMethod(embedding, hash_ids),
                buffers,
                (input_ids_T,),
                {"document_positions_T": document_positions_T},
            )

        return reference


if __name__ == "__main__":
    unittest.main()
