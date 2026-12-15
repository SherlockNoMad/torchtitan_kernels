# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.cross_entropy_and_logsumexp``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import cross_entropy_and_logsumexp as op

# Models whose LM head returns fp32 logits; the others return bf16.
FP32_LOGITS = {"Muse Spark 816B-A42B", "Inkling2 2-small"}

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

    def torchtitan_reference(self):
        from torchtitan.components.loss import cross_entropy_and_logsumexp

        return inspect.unwrap(cross_entropy_and_logsumexp)


if __name__ == "__main__":
    unittest.main()
