# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sparse_indexer_scores``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import sparse_indexer_scores as op

# (num_tokens, dims): every model's dims at a few token counts, each forward
# launch shape among them (at H = 32: up to 32, 128 and more tokens).
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 64, 2)]


def make_valid(num_tokens, num_slots):
    """Usable slots first: early tokens of a document have fewer candidates."""
    num_valid_T = torch.randint(num_slots + 1, (num_tokens,), device="cuda")
    num_valid_T[0] = num_slots
    return torch.arange(num_slots, device="cuda") < num_valid_T.unsqueeze(-1)


class TestSparseIndexerScores(OpContract, unittest.TestCase):
    OP = staticmethod(op.sparse_indexer_scores)
    NATIVE = staticmethod(op.native_sparse_indexer_scores)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        num_heads, num_slots = dims["H"], dims["K"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # q . k over a 128-wide indexer head; the weights carry the softmax
        # scale and 1 / sqrt(H).
        logits_THK = (
            torch.randn(num_tokens, num_heads, num_slots, **kw)
            .mul_(8)
            .requires_grad_(True)
        )
        idx_w_TH = (
            torch.randn(num_tokens, num_heads, **kw)
            .mul_((128 * num_heads) ** -0.5)
            .requires_grad_(True)
        )
        valid_TK = make_valid(num_tokens, num_slots)
        return [logits_THK, idx_w_TH, valid_TK], [
            torch.randn(num_tokens, num_slots, **kw)
        ]

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (a
        # microbatch's smaller K, a K that isn't a multiple of 4) run native,
        # through the triton backend too.
        native = op.native_sparse_indexer_scores
        for case, uses_native in [
            (CASES[0], False),
            ((129, {"H": 64, "K": 256}), True),
            ((129, {"H": 32, "K": 302}), True),
        ]:
            primals, tangents = self.make_inputs(case)
            with self.subTest(case=case), mock.patch.object(
                op, "native_sparse_indexer_scores", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_nonfinite_logits(self):
        # +inf, -inf, NaN and -0.0 logits, a zero weight against an infinite
        # logit (a NaN product), infinite and NaN tangents, and a token whose
        # every ReLU is 0: every bitwise backend matches native byte for byte,
        # NaN payloads included.
        inf, nan = float("inf"), float("nan")
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        for dims in op.MODEL_DIMS.values():
            primals, (grad_TK,) = self.make_inputs((256, dims))
            logits_THK, idx_w_TH, valid_TK = primals
            with torch.no_grad():
                logits_THK[3, 0, :4] = torch.tensor([inf, -inf, nan, -0.0])
                logits_THK[4, 1, 5] = inf
                idx_w_TH[4, 1] = 0.0
                logits_THK[5] = -1.0
                grad_TK[6, :2] = torch.tensor([inf, nan])
                valid_TK[3:7] = True
            want = forward_backward(type(self).NATIVE, primals, [grad_TK])
            for backend in backends:
                with self.subTest(dims=dims, backend=backend):
                    got = forward_backward(
                        self._op, primals, [grad_TK], backend=backend
                    )
                    self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v4.compressor import _weighted_relu_scores

        return inspect.unwrap(_weighted_relu_scores)


if __name__ == "__main__":
    unittest.main()
