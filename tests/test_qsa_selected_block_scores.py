# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.qsa_selected_block_scores``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import qsa_selected_block_scores as op
from torchtitan_kernels.kernels.triton.qsa_selected_block_scores import (
    kernels as triton_kernels,
)

# Distinct dims (Flash Next and Qwen4 share their indexer).
DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())

# torchtitan calls the region once per chunk of the indexer's chunk_size
# queries (QSAIndexer.forward in torchtitan/models/qwen3_8_flash_next/
# attention.py), with G = min(num_tokens // compress_ratio, window)
# candidate blocks: the microbatch's complete blocks, or the chunk's window
# of them, ceil((chunk_size + max_context_length - 1) / compress_ratio).
CHUNK_SIZE = 1024
COMPRESS_RATIO = 4
# The window at 4K context.
NUM_CANDIDATE_BLOCKS = 1280

# (num_queries, num_candidate_blocks, dims): a full chunk of 1024 queries,
# then shorter last chunks.
CASES = [(q, NUM_CANDIDATE_BLOCKS, dims) for dims in DIMS for q in (1024, 129, 2)]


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

    def model_case(self, model, dims, num_tokens):
        # One call's shape: a chunk of at most CHUNK_SIZE queries, so a model
        # never runs Q = num_tokens above it.
        num_candidates = min(num_tokens // COMPRESS_RATIO, NUM_CANDIDATE_BLOCKS)
        return (min(num_tokens, CHUNK_SIZE), num_candidates, dims)

    def make_inputs(self, case, seed=0):
        num_queries, num_candidates, dims = case
        # B = min(token_budget // compress_ratio, num complete blocks).
        num_selected = min(dims["B"], num_candidates)
        torch.manual_seed(seed)
        # Normalized, rotated queries and pooled keys, upcast to fp32.
        query_QHK = (
            torch.randn(num_queries, dims["H"], dims["K"], device="cuda")
            .bfloat16()
            .float()
            .requires_grad_(True)
        )
        key_GK = (
            torch.randn(num_candidates, dims["K"], device="cuda")
            .bfloat16()
            .float()
            .requires_grad_(True)
        )
        blocks_QB = make_blocks(num_queries, num_candidates, num_selected)
        grad_QB = torch.randn(num_queries, num_selected, device="cuda")
        return [query_QHK, key_GK, blocks_QB], [grad_QB]

    def scalars(self, case):
        *_, dims = case
        return dict(scale=dims["K"] ** -0.5)

    def test_triton_falls_back_to_native(self):
        # The model shapes run the fused forward; from Q * H <= 16 (where
        # cuBLAS sums in another order) and at other head counts, native's
        # einsum and the kernels after it; inputs no kernel takes (64 heads,
        # whose sum ATen splits across warps, or a strided key) run native,
        # through the triton backend too. The gradients have native's strides
        # (the key's is transposed), so the ops after them see native's
        # layouts.
        native = op.native_qsa_selected_block_scores
        many_heads = dict(DIMS[0], H=64)
        two_heads = dict(DIMS[0], H=2)
        for case, path, transpose_key in [
            (CASES[0], "fused", False),
            ((5, NUM_CANDIDATE_BLOCKS, DIMS[0]), "fused", False),
            ((4, NUM_CANDIDATE_BLOCKS, DIMS[0]), "einsum", False),
            ((129, NUM_CANDIDATE_BLOCKS, two_heads), "einsum", False),
            ((129, NUM_CANDIDATE_BLOCKS, many_heads), "native", False),
            ((129, NUM_CANDIDATE_BLOCKS, DIMS[0]), "native", True),
        ]:
            primals, tangents = self.make_inputs(case)
            if transpose_key:
                primals[1] = primals[1].detach().t().contiguous().t().requires_grad_()
            kw = self.scalars(case)
            with (
                self.subTest(case=case, transpose_key=transpose_key),
                mock.patch.object(
                    op, "native_qsa_selected_block_scores", wraps=native
                ) as native_spy,
                mock.patch.object(
                    triton_kernels, "fused_forward", wraps=triton_kernels.fused_forward
                ) as fused_spy,
            ):
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(native_spy.called, path == "native")
                self.assertEqual(fused_spy.called, path == "fused")
                want = forward_backward(native, primals, tangents, **kw)
                self.assert_bitwise(got, want)
                self.assertEqual([g.stride() for g in got], [w.stride() for w in want])

    def test_nonfinite_scores(self):
        # Scores that are +-inf, NaN, exact zeros (the ReLU's edge) or
        # tiny, and NaN, inf, -0 and subnormal tangents (native's atomic
        # scatter-add flushes those outside deterministic mode): every
        # bitwise backend matches native byte for byte, outputs and
        # gradients.
        inf, nan = float("inf"), float("nan")
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        for dims in DIMS:
            case = (129, NUM_CANDIDATE_BLOCKS, dims)
            primals, tangents = self.make_inputs(case)
            query_QHK, key_GK, _ = primals
            (grad_QB,) = tangents
            with torch.no_grad():
                query_QHK[0] *= 1e30
                query_QHK[1] = 0.0
                query_QHK[2, 0, 0] = nan
                query_QHK[3, 1] = inf
                query_QHK[4] *= 1e-30
                key_GK[5] = 0.0
                key_GK[6, 3] = nan
                grad_QB[7, :4] = torch.tensor([inf, nan, -0.0, -inf])
                grad_QB[8] *= 1e-40
                grad_QB[9, :2] = torch.tensor([1e-45, -1e-45])
            kw = self.scalars(case)
            want = forward_backward(type(self).NATIVE, primals, tangents, **kw)
            for backend in backends:
                with self.subTest(dims=dims, backend=backend):
                    got = forward_backward(
                        self._op, primals, tangents, backend=backend, **kw
                    )
                    self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.attention import (
            _selected_block_scores,
        )

        return inspect.unwrap(_selected_block_scores)


if __name__ == "__main__":
    unittest.main()
