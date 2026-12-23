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
from unittest import mock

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

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (V < 16384,
        # fp16 logits) run native, through the triton backend too.
        native = op.native_cross_entropy_loss
        for case, uses_native in [
            (CASES[0], False),
            ((129, {"V": 8192}, torch.bfloat16), True),
            ((129, {"V": 32000}, torch.float16), True),
        ]:
            primals, tangents = self.make_inputs(case)
            with self.subTest(case=case), mock.patch.object(
                op, "native_cross_entropy_loss", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_nonfinite_rows(self):
        # Rows with +inf, -inf or NaN logits (one each, then all three), and
        # a row of all -inf: every bitwise backend matches native byte for
        # byte, NaN payloads included. Labeled, they make the loss NaN (the
        # -inf row's label is its -inf logit); ignored, the loss stays finite
        # and their gradient rows are NaN. Also fp32 rows that start
        # mid-vector (V % 4 != 0, from a chunk view). The triton backend
        # runs a program per row at 256, 257 and 610 tokens (and 1100, where
        # nll_loss sums the loss), splits each fp32 row across programs at 18
        # (few rows), and runs its small-batch kernel on bf16 rows at 17
        # tokens (each row in registers) and 64 (V = 248320: part of each row
        # read twice).
        inf, nan = float("inf"), float("nan")
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        cases = [
            ((256, op.MODEL_DIMS["Llama 3 8B"], torch.bfloat16), False),
            ((257, op.MODEL_DIMS["Inkling2 2-small"], torch.float32), True),
            ((17, op.MODEL_DIMS["Llama 3 8B"], torch.bfloat16), False),
            ((64, op.MODEL_DIMS["Qwen3.5 397B-A17B"], torch.bfloat16), False),
            ((1100, op.MODEL_DIMS["Kimi K3.1 Kimi-K3.1-Pro"], torch.bfloat16), False),
            ((18, op.MODEL_DIMS["Inkling2 2-small"], torch.float32), True),
            ((610, op.MODEL_DIMS["Inkling2 2-small"], torch.float32), True),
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

    def test_cuda_graph_split_rows(self):
        # test_cuda_graph runs 256 tokens: a program per row. The triton
        # backend splits rows across programs (cooperative launches) at 17
        # and 64 bf16 rows (the small-batch kernel) and at 18 fp32 rows;
        # captured, they match native too.
        if "triton" not in self._accelerated_backends():
            self.skipTest("no triton backend")
        for case in [
            (17, op.MODEL_DIMS["Llama 3 8B"], torch.bfloat16),
            (64, op.MODEL_DIMS["Qwen3.5 397B-A17B"], torch.bfloat16),
            (18, op.MODEL_DIMS["Inkling2 2-small"], torch.float32),
        ]:
            primals, tangents = self.make_inputs(case)
            static = [primals[0].detach().requires_grad_(True), primals[1]]
            with self.subTest(case=case):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    forward_backward(self._op, static, tangents, backend="triton")
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = forward_backward(
                        self._op, static, tangents, backend="triton"
                    )
                graph.replay()
                self.assert_bitwise(
                    captured, forward_backward(type(self).NATIVE, primals, tangents)
                )

    def test_unaligned_bf16_logits(self):
        # bf16 logits that start at an odd element (a view of a flat buffer):
        # native's order is the aligned one (it reads a fresh fp32 copy), and
        # the triton kernels load the logits without assuming 4-byte
        # alignment. A program per row at 256 tokens, the small-batch kernel
        # at 17.
        if "triton" not in self._accelerated_backends():
            self.skipTest("no triton backend")
        vocab_size = op.MODEL_DIMS["Llama 3 8B"]["V"]
        for num_tokens in (256, 17):
            with self.subTest(num_tokens=num_tokens):
                torch.manual_seed(num_tokens)
                buffer = torch.randn(
                    num_tokens * vocab_size + 1, device="cuda", dtype=torch.bfloat16
                ).mul_(4)
                pred_TV = buffer[1:].view(num_tokens, vocab_size).requires_grad_(True)
                labels_T = make_labels(num_tokens, vocab_size)
                primals = [pred_TV, labels_T]
                tangents = [torch.rand((), device="cuda")]
                self.assert_bitwise(
                    forward_backward(self._op, primals, tangents, backend="triton"),
                    forward_backward(type(self).NATIVE, primals, tangents),
                )

    def test_out_of_range_label_asserts(self):
        # The triton kernels assert that each label is in [0, V) or
        # IGNORE_INDEX, as native's nll_loss does, rather than read outside
        # the row. A device assert ends the CUDA context: run in a subprocess.
        # fp32 rows split across programs at 4 rows, the bf16 small-batch
        # kernel at 4, and a program per row at 256.
        for dtype, num_tokens in (("float32", 4), ("bfloat16", 4), ("bfloat16", 256)):
            code = (
                "import torch\n"
                "from torchtitan_kernels.interfaces import cross_entropy_loss as op\n"
                f"pred_TV = torch.zeros({num_tokens}, 16384, device='cuda',"
                f" dtype=torch.{dtype})\n"
                f"labels_T = torch.zeros({num_tokens}, device='cuda', dtype=torch.long)\n"
                "labels_T[1:4] = torch.tensor([16384, 1, op.IGNORE_INDEX])\n"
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
            # Without the assert, label V reads the next row and the call
            # passes.
            with self.subTest(dtype=dtype, num_tokens=num_tokens):
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("device-side assert triggered", result.stderr)

    def torchtitan_reference(self):
        from torchtitan.components.loss import cross_entropy_loss

        return inspect.unwrap(cross_entropy_loss)


if __name__ == "__main__":
    unittest.main()
