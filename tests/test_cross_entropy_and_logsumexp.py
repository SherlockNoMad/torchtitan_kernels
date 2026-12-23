# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.cross_entropy_and_logsumexp``."""

import inspect
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

from contract import forward_backward, OpContract
from test_cross_entropy_loss import FP32_LOGITS, make_labels
from torchtitan_kernels.interfaces import cross_entropy_and_logsumexp as op

# (num_tokens, dims, logits dtype): every vocab at a few token counts.
CASES = [
    (t, dims, torch.float32 if model in FP32_LOGITS else torch.bfloat16)
    for model, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
]


class TestCrossEntropyAndLogsumexp(OpContract, unittest.TestCase):
    OP = staticmethod(op.cross_entropy_and_logsumexp)
    NATIVE = staticmethod(op.native_cross_entropy_and_logsumexp)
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
        # The summed loss is divided by the step's token count; the z-loss
        # sum(lse ** 2) sends lse a gradient proportional to lse.
        grad_ce = torch.rand((), device="cuda") / num_tokens
        grad_lse_T = torch.randn(num_tokens, device="cuda") / num_tokens
        return [pred_TV, labels_T], [grad_ce, grad_lse_T]

    def test_triton_label_gradient(self):
        # The label's gradient adds native's scatter-add of -grad_ce into
        # zeros. ATen's atomic add flushes a denormal to zero, and under
        # deterministic algorithms index_put's plain add keeps it. A denormal
        # grad_ce shows the flush, and a zero one the sign of the label's zero
        # (tiny grad_lse makes the softmax term +-0). Aligned rows and
        # unaligned ones (V % 4 != 0), which run the other backward kernel.
        (pred_TV, labels_T), (_, grad_lse_T) = self.make_inputs(CASES[0])
        vocab_size = pred_TV.shape[1]
        unaligned_labels_T = torch.where(labels_T == vocab_size - 1, 0, labels_T)
        unaligned_pred_TV = pred_TV.detach()[:, :-1].contiguous().requires_grad_(True)
        unaligned = [unaligned_pred_TV, unaligned_labels_T]
        for primals in ([pred_TV, labels_T], unaligned):
            for grad_ce in (1e-39, 0.0):
                tangents = [torch.tensor(grad_ce, device="cuda"), grad_lse_T * 1e-40]
                for deterministic in (False, True):
                    with self.subTest(
                        V=primals[0].shape[1],
                        grad_ce=grad_ce,
                        deterministic=deterministic,
                    ):
                        before = torch.are_deterministic_algorithms_enabled()
                        torch.use_deterministic_algorithms(deterministic)
                        try:
                            got = forward_backward(
                                self._op, primals, tangents, backend="triton"
                            )
                            want = forward_backward(
                                op.native_cross_entropy_and_logsumexp,
                                primals,
                                tangents,
                            )
                        finally:
                            torch.use_deterministic_algorithms(before)
                        self.assert_bitwise(got, want)

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (V outside
        # [16384, 262144], fp16 logits) run native, through the triton backend
        # too.
        native = op.native_cross_entropy_and_logsumexp
        for case, uses_native in [
            (CASES[0], False),
            ((129, {"V": 8192}, torch.bfloat16), True),
            ((2, {"V": 300000}, torch.bfloat16), True),
            ((129, {"V": 32000}, torch.float16), True),
        ]:
            primals, tangents = self.make_inputs(case)
            with self.subTest(case=case), mock.patch.object(
                op, "native_cross_entropy_and_logsumexp", wraps=native
            ) as spy:
                got = forward_backward(self._op, primals, tangents, backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, tangents))

    def test_nonfinite_rows(self):
        # Rows with +inf, -inf or NaN logits (one each, then all three), and
        # a row of all -inf: every bitwise backend matches native byte for
        # byte, NaN payloads included. Labeled, they make ce NaN (the -inf
        # row's label is its -inf logit); ignored, ce stays finite and their
        # gradient rows are NaN. On GB300 the cases run each forward path:
        # one program per row or split over several, rows aligned or not
        # (V % 4 != 0, from a chunk view that starts mid-vector).
        inf, nan = float("inf"), float("nan")
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        if not backends:
            self.skipTest("no backend besides native claims bitwise")
        dims = op.MODEL_DIMS
        cases = [
            ((256, dims["Llama 3 8B"], torch.bfloat16), False),
            ((256, dims["Qwen3.5 397B-A17B"], torch.bfloat16), False),
            ((256, dims["Inkling2 2-small"], torch.float32), False),
            ((610, dims["Inkling2 2-small"], torch.float32), True),
        ]
        for case, view in cases:
            for labeled in (True, False):
                (pred_TV, labels_T), tangents = self.make_inputs(case)
                if view:  # from row 1
                    pred_TV = pred_TV.detach()[1:].requires_grad_(True)
                    labels_T, tangents = labels_T[1:], [tangents[0], tangents[1][1:]]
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

    def test_forward_without_grad(self):
        # A call autograd won't record skips the softmax's row sum, which only
        # the backward reads: the outputs still match native byte for byte,
        # on each forward path (a row split over programs at 16 and 17 rows,
        # aligned or not; a program per row at 1024), with non-finite rows.
        if "triton" not in self._accelerated_backends():
            self.skipTest("no triton backend")
        inf, nan = float("inf"), float("nan")
        dims = op.MODEL_DIMS
        for case in [
            (16, dims["Qwen3.5 397B-A17B"], torch.bfloat16),
            (17, dims["Inkling2 2-small"], torch.float32),
            (300, dims["Kimi K3.1 Kimi-K3.1-Pro"], torch.bfloat16),
            (1024, dims["Kimi K3.1 Kimi-K3.1-Pro"], torch.bfloat16),
        ]:
            (pred_TV, labels_T), _ = self.make_inputs(case)
            pred_TV = pred_TV.detach()
            pred_TV[3, 5] = inf
            pred_TV[4, 6] = nan
            pred_TV[5] = -inf
            labels_T[3:6] = torch.tensor([5, 6, 0])
            want = type(self).NATIVE(pred_TV, labels_T)
            for mode in (torch.no_grad, torch.inference_mode):
                with self.subTest(case=case, mode=mode.__name__), mode():
                    got = self._op(pred_TV, labels_T, backend="triton")
                    self.assert_bitwise(got, want)

    def test_forward_without_grad_lane_split(self):
        # Rows of V <= 130560, which native never splits, split their lanes
        # over 32 (up to 8 rows) or 16 programs per row in a forward
        # autograd won't record, below the bound _lane_split sets; past it
        # (80 rows here) a program per row runs. Outputs match native byte
        # for byte either side, with non-finite rows and ignored labels, and
        # replayed from a CUDA graph (the ticket counter resets each call).
        if "triton" not in self._accelerated_backends():
            self.skipTest("no triton backend")
        from torchtitan_kernels.kernels.triton.cross_entropy_and_logsumexp import (
            kernels,
        )

        inf, nan = float("inf"), float("nan")
        dims = op.MODEL_DIMS
        cases = [
            # (num_tokens, model, programs per row, or None: a program per row)
            (2, "DeepSeek-V3 671B", 32),
            (16, "DeepSeek-V3 671B", 16),
            (33, "DeepSeek-V3 671B", 16),
            (64, "DeepSeek-V3 671B", 16),
            (79, "DeepSeek-V3 671B", 16),
            (80, "DeepSeek-V3 671B", None),
            (2, "Llama 3 8B", 32),
            (16, "Llama 3 8B", 16),
            (33, "Llama 3 8B", 16),
            (64, "Llama 3 8B", 16),
            (80, "Llama 3 8B", None),
        ]
        for num_tokens, model, programs in cases:
            case = (num_tokens, dims[model], torch.bfloat16)
            split = kernels._lane_split(num_tokens, dims[model]["V"])
            self.assertEqual(split and split[0], programs, case)
            (pred_TV, labels_T), _ = self.make_inputs(case)
            pred_TV = pred_TV.detach()
            labels_T[1] = op.IGNORE_INDEX
            if num_tokens > 5:
                pred_TV[3, 5] = inf
                pred_TV[4, 6] = nan
                pred_TV[5] = -inf
                labels_T[3:6] = torch.tensor([5, 6, 0])
            want = type(self).NATIVE(pred_TV, labels_T)
            for mode in (torch.no_grad, torch.inference_mode):
                with self.subTest(case=case, mode=mode.__name__), mode():
                    got = self._op(pred_TV, labels_T, backend="triton")
                    self.assert_bitwise(got, want)

        # A no-grad call captured on a fresh stream, replayed on new inputs.
        case = (16, dims["DeepSeek-V3 671B"], torch.bfloat16)
        (pred_TV, labels_T), _ = self.make_inputs(case)
        pred_TV = pred_TV.detach()
        with torch.no_grad():
            self._op(pred_TV, labels_T, backend="triton")  # compiled
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                got = self._op(pred_TV, labels_T, backend="triton")
        for seed in (1, 2, 3):
            (new_pred_TV, new_labels_T), _ = self.make_inputs(case, seed=seed)
            pred_TV.copy_(new_pred_TV.detach())
            labels_T.copy_(new_labels_T)
            graph.replay()
            want = type(self).NATIVE(pred_TV, labels_T)
            with self.subTest(replay=seed):
                self.assert_bitwise(got, want)

    def test_out_of_range_label_asserts(self):
        # The triton kernels assert that each label is in [0, V) or
        # IGNORE_INDEX, as native's gather does, rather than read outside the
        # row. A device assert ends the CUDA context: run in a subprocess.
        # A program per row (V = 16384), and rows split over programs.
        for vocab_size in (16384, 248320):
            code = (
                "import torch\n"
                "from torchtitan_kernels.interfaces import "
                "cross_entropy_and_logsumexp as op\n"
                f"pred_TV = torch.zeros(4, {vocab_size}, device='cuda')\n"
                f"labels_T = torch.tensor([0, {vocab_size}, 1, op.IGNORE_INDEX], "
                "device='cuda')\n"
                "op.cross_entropy_and_logsumexp(pred_TV, labels_T, backend='triton')\n"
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
            with self.subTest(vocab_size=vocab_size):
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("device-side assert triggered", result.stderr)

    def torchtitan_reference(self):
        from torchtitan.components.loss import cross_entropy_and_logsumexp

        return inspect.unwrap(cross_entropy_and_logsumexp)


if __name__ == "__main__":
    unittest.main()
