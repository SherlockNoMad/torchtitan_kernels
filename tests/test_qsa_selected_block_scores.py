# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.qsa_selected_block_scores``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import qsa_selected_block_scores as op

# Distinct dims (Flash Next and Qwen4 share their indexer).
DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())

# A chunk's window of candidate blocks at 4K context:
# ceil((chunk_size 1024 + 4096 - 1) / compress_ratio 4).
NUM_CANDIDATE_BLOCKS = 1280

# (num_queries, dims): a full chunk of 1024 queries, then shorter last chunks.
CASES = [(q, dims) for dims in DIMS for q in (1024, 129, 2)]


def make_blocks(num_queries, num_blocks, num_selected):
    """Ascending distinct block ids per query, then -1 (padding selects none)."""
    ids_QB = (
        torch.rand(num_queries, num_blocks, device="cuda")
        .argsort(-1)[:, :num_selected]
        .sort(-1)
        .values
    )
    num_valid_Q = torch.randint(num_selected + 1, (num_queries,), device="cuda")
    num_valid_Q[0], num_valid_Q[-1] = num_selected, 0
    valid_QB = torch.arange(num_selected, device="cuda") < num_valid_Q[:, None]
    return torch.where(valid_QB, ids_QB, -1)


class TestQsaSelectedBlockScores(OpContract, unittest.TestCase):
    OP = staticmethod(op.qsa_selected_block_scores)
    NATIVE = staticmethod(op.native_qsa_selected_block_scores)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    # The block keys are shared by every query of the chunk.
    NON_TOKEN_PRIMALS = (1,)

    def make_inputs(self, case, seed=0):
        num_queries, dims = case
        torch.manual_seed(seed)
        # Normalized, rotated queries and pooled keys, upcast to fp32.
        query_QHK = (
            torch.randn(num_queries, dims["H"], dims["K"], device="cuda")
            .bfloat16()
            .float()
            .requires_grad_(True)
        )
        key_GK = (
            torch.randn(NUM_CANDIDATE_BLOCKS, dims["K"], device="cuda")
            .bfloat16()
            .float()
            .requires_grad_(True)
        )
        blocks_QB = make_blocks(num_queries, NUM_CANDIDATE_BLOCKS, dims["B"])
        grad_QB = torch.randn(num_queries, dims["B"], device="cuda")
        return [query_QHK, key_GK, blocks_QB], [grad_QB]

    def scalars(self, case):
        _, dims = case
        return dict(scale=dims["K"] ** -0.5)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.attention import (
            _selected_block_scores,
        )

        return inspect.unwrap(_selected_block_scores)


if __name__ == "__main__":
    unittest.main()
