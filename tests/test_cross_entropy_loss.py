# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.cross_entropy_loss``."""

import inspect
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import cross_entropy_loss as op

# Models whose LM head returns fp32 logits; the others return bf16.
FP32_LOGITS = {"Muse Glimmer 30B", "Muse Spark 816B-A42B", "Inkling2 2-small"}

# (num_tokens, dims, logits dtype): every vocab at a few token counts.
CASES = [
    (t, dims, torch.float32 if model in FP32_LOGITS else torch.bfloat16)
    for model, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
]


def make_labels(num_tokens, vocab_size):
    """Target ids in range, with about one in eight ignored (padding, masked)."""
    labels_T = torch.randint(vocab_size, (num_tokens,), device="cuda")
    ignored_T = torch.rand(num_tokens, device="cuda") < 1 / 8
    ignored_T[0], ignored_T[-1] = False, True
    return labels_T.masked_fill(ignored_T, op.IGNORE_INDEX)


class TestCrossEntropyLoss(OpContract, unittest.TestCase):
    OP = staticmethod(op.cross_entropy_loss)
    NATIVE = staticmethod(op.native_cross_entropy_loss)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (
            num_tokens,
            dims,
            torch.float32 if model in FP32_LOGITS else torch.bfloat16,
        )

    def make_inputs(self, case, seed=0):
        num_tokens, dims, dtype = case
        torch.manual_seed(seed)
        pred_TV = (
            torch.randn(num_tokens, dims["V"], device="cuda", dtype=dtype)
            .mul_(4)
            .requires_grad_(True)
        )
        labels_T = make_labels(num_tokens, dims["V"])
        # The summed loss is divided by the step's token count.
        return [pred_TV, labels_T], [torch.rand((), device="cuda") / num_tokens]

    def unsupported_inputs(self, backend):
        # V < 16384, fp16 logits: the triton kernels don't take them.
        cases = [(129, {"V": 8192}, torch.bfloat16), (129, {"V": 32000}, torch.float16)]
        return [self.make_inputs(case)[0] for case in cases]

    def test_vocab_shard_raises(self):
        # At TP > 1 torchtitan passes this rank's vocab shard and the full
        # vocabulary size; no backend computes vocab-parallel cross-entropy.
        (pred_TV, labels_T), _ = self.make_inputs(CASES[0])
        vocab_size = pred_TV.shape[-1]
        for backend in [b.value for b in op.Backend]:
            with self.subTest(backend=backend):
                self._op(
                    pred_TV, labels_T, global_vocab_size=vocab_size, backend=backend
                )
                with self.assertRaisesRegex(ValueError, "vocab-parallel"):
                    self._op(
                        pred_TV,
                        labels_T,
                        global_vocab_size=8 * vocab_size,
                        backend=backend,
                    )

    def test_reduction(self):
        # "none" (native only) gives each token's loss, as torchtitan's TP-1
        # path does; other reductions raise on every backend, as in torchtitan.
        primals, _ = self.make_inputs(CASES[0])
        tangents = [torch.randn(primals[0].shape[0], device="cuda")]

        def per_token(pred_TV, labels_T):
            return torch.nn.functional.cross_entropy(
                pred_TV.float(),
                labels_T,
                reduction="none",
                ignore_index=op.IGNORE_INDEX,
            )

        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, reduction="none"),
            forward_backward(per_token, primals, tangents),
        )
        with self.assertRaisesRegex(ValueError, 'reduction="sum" only'):
            self._op(*primals, reduction="none", backend="triton")
        for backend in [b.value for b in op.Backend]:
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, "Unsupported"):
                    self._op(*primals, reduction="mean", backend=backend)

    def test_nonfinite_rows(self):
        # Rows with +inf, -inf or NaN logits (one each, then all three), and
        # a row of all -inf: every bitwise backend matches native byte for
        # byte, NaN payloads included. Labeled, they make the loss NaN (the
        # -inf row's label is its -inf logit); ignored, the loss stays finite
        # and their gradient rows are NaN. Also fp32 rows that start
        # mid-vector (V % 4 != 0, from a chunk view).
        inf, nan = float("inf"), float("nan")
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        cases = [
            ((256, op.MODEL_DIMS["Llama 3 8B"], torch.bfloat16), False),
            ((257, op.MODEL_DIMS["Inkling2 2-small"], torch.float32), True),
        ]
        for case, view in cases:
            for labeled in (True, False):
                (pred_TV, labels_T), tangents = self.make_inputs(case)
                if view:  # from row 1
                    pred_TV = pred_TV.detach()[1:].requires_grad_(True)
                    labels_T = labels_T[1:]
                with torch.no_grad():
                    pred_TV[3, 5] = inf
                    pred_TV[4, 6] = -inf
                    pred_TV[5, 7] = nan
                    pred_TV[6, 8:11] = torch.tensor([inf, -inf, nan])
                    pred_TV[7] = -inf
                if labeled:
                    labels_T[3:8] = torch.tensor([5, 6, 7, 8, 0])
                else:
                    labels_T[3:8] = op.IGNORE_INDEX
                    labels_T[4] = 0
                primals = [pred_TV, labels_T]
                want = forward_backward(type(self).NATIVE, primals, tangents)
                for backend in backends:
                    with self.subTest(case=case, labeled=labeled, backend=backend):
                        got = forward_backward(
                            self._op, primals, tangents, backend=backend
                        )
                        self.assert_bitwise(got, want)

    def test_out_of_range_label_asserts(self):
        # The triton kernels assert that each label is in [0, V) or
        # IGNORE_INDEX, as native's nll_loss does, rather than read outside
        # the row. A device assert ends the CUDA context: run in a subprocess.
        code = (
            "import torch\n"
            "from torchtitan_kernels.interfaces import cross_entropy_loss as op\n"
            "pred_TV = torch.zeros(4, 16384, device='cuda')\n"
            "labels_T = torch.tensor([0, 16384, 1, op.IGNORE_INDEX], device='cuda')\n"
            "op.cross_entropy_loss(pred_TV, labels_T, backend='triton')\n"
            "torch.cuda.synchronize()\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=600,
        )
        # Without the assert, label V reads the next row and the call passes.
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("device-side assert triggered", result.stderr)

    def torchtitan_reference(self):
        from torchtitan.components.loss import cross_entropy_loss

        return inspect.unwrap(cross_entropy_loss)


if __name__ == "__main__":
    unittest.main()
