# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.moe_router_topk``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import moe_router_topk as op

_DIMS = sorted({tuple(d.items()) for d in op.MODEL_DIMS.values()})

# (num_tokens, dims, with bias, tied scores): every model's dims at a few token
# counts, with and without the bias; then scores on a coarse grid, so experts
# tie at the k-th value, and dims no model uses.
CASES = (
    [
        (t, dict(dims), bias, False)
        for dims in _DIMS
        for t in (256, 129, 2)
        for bias in (True, False)
    ]
    + [
        (t, dict(dims), bias, True)
        for dims in _DIMS
        for t in (256, 7)
        for bias in (True, False)
    ]
    + [
        (300, {"E": 8, "K": 8}, False, False),
        (300, {"E": 1000, "K": 64}, True, True),
        (300, {"E": 2, "K": 1}, True, True),
    ]
)


def _expected_ids(scores_TE, expert_bias_E, top_k):
    """The documented selection and column order, from stable sorts."""
    s_TE = scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
    # Ties toward the smaller index: a stable sort by descending score.
    picked_TK = torch.sort(s_TE, dim=-1, descending=True, stable=True).indices
    picked_TK = picked_TK[:, :top_k]
    kth_T1 = s_TE.gather(-1, picked_TK).min(-1, keepdim=True).values
    # Above the k-th value in ascending id, then the ids equal to it.
    ids_TK = picked_TK.sort(dim=-1).values
    rank_TK = torch.where(s_TE.gather(-1, ids_TK) > kth_T1, 0, 1)
    return ids_TK.gather(-1, torch.sort(rank_TK, dim=-1, stable=True).indices)


class TestMoeRouterTopk(OpContract, unittest.TestCase):
    OP = staticmethod(op.moe_router_topk)
    NATIVE = staticmethod(op.native_moe_router_topk)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, model in op.EXPERT_BIAS_MODELS, False)

    def scalars(self, case):
        return {"top_k": case[1]["K"]}

    def make_inputs(self, case, seed=0):
        num_tokens, dims, bias, tied = case
        torch.manual_seed(seed)
        if tied:
            scores_TE = torch.randint(0, 8, (num_tokens, dims["E"]), device="cuda") / 8
        else:
            scores_TE = torch.randn(num_tokens, dims["E"], device="cuda").sigmoid()
        expert_bias_E = None
        if bias:
            expert_bias_E = 1e-2 * torch.randn(dims["E"], device="cuda")
            if tied:
                expert_bias_E = expert_bias_E.round(decimals=1)
        return [scores_TE, expert_bias_E], [None]

    def torchtitan_reference(self):
        from torchtitan.models.common.moe import moe

        if not hasattr(moe, "_topk_experts"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(moe._topk_experts)

    def test_column_order(self):
        # torch.topk(sorted=False) on CUDA: ties at the k-th value toward the
        # smaller index; ids above it in ascending order, then the ties.
        for case in self.CASES:
            with self.subTest(case=case):
                (scores_TE, expert_bias_E), _ = self.make_inputs(case)
                got_TK = op.native_moe_router_topk(
                    scores_TE, expert_bias_E, **self.scalars(case)
                )
                want_TK = _expected_ids(scores_TE, expert_bias_E, case[1]["K"])
                self.assertTrue(torch.equal(got_TK, want_TK))


if __name__ == "__main__":
    unittest.main()
