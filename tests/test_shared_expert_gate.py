# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.shared_expert_gate``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import shared_expert_gate as op

# (num_tokens, dims): every distinct model dims at a few token counts.
_DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())
CASES = [(t, dims) for dims in _DIMS for t in (256, 129, 2)]


class TestSharedExpertGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.shared_expert_gate)
    NATIVE = staticmethod(op.native_shared_expert_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        gate_T1 = torch.randn(num_tokens, 1, **kw).requires_grad_(True)
        out_TD = torch.randn(num_tokens, dims["D"], **kw).requires_grad_(True)
        return [gate_T1, out_TD], [torch.randn(num_tokens, dims["D"], **kw)]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.moe import sigmoid_gate

        return inspect.unwrap(sigmoid_gate)


if __name__ == "__main__":
    unittest.main()
