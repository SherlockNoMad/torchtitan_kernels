# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.moe_router_topk``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import OpContract, forward_backward
from torchtitan_kernels.interfaces import moe_router_topk as op

KERNEL = "torchtitan_kernels.interfaces.moe_router_topk.moe_router_topk"

_DIMS = sorted({tuple(d.items()) for d in op.MODEL_DIMS.values()})

# (num_tokens, dims, with bias, scores): every model's dims at a few token
# counts, with and without the bias; then scores on a coarse grid ("tied"), so
# experts tie at the k-th value; scores of signed zeros, infinities, NaN and
# denormals ("special"); and dims no model uses.
CASES = (
    [
        (t, dict(dims), bias, "random")
        for dims in _DIMS
        for t in (256, 129, 2)
        for bias in (True, False)
    ]
    + [
        (t, dict(dims), bias, kind)
        for dims in _DIMS
        for t in (256, 7)
        for bias in (True, False)
        for kind in ("tied", "special")
    ]
    + [
        (300, {"E": 8, "K": 8}, False, "random"),
        (300, {"E": 1000, "K": 64}, True, "tied"),
        (300, {"E": 2, "K": 1}, True, "tied"),
        (4096, {"E": 6, "K": 1}, False, "special"),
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
        return (num_tokens, dims, model in op.EXPERT_BIAS_MODELS, "random")

    def scalars(self, case):
        return {"top_k": case[1]["K"]}

    def make_inputs(self, case, seed=0):
        num_tokens, dims, bias, kind = case
        torch.manual_seed(seed)
        shape = (num_tokens, dims["E"])
        if kind == "tied":
            scores_TE = torch.randint(0, 8, shape, device="cuda") / 8
        elif kind == "special":
            values = torch.tensor(
                [0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1.0, 1e-45],
                device="cuda",
            )
            scores_TE = values[torch.randint(0, len(values), shape, device="cuda")]
        else:
            scores_TE = torch.randn(shape, device="cuda").sigmoid()
        expert_bias_E = None
        if bias:
            expert_bias_E = 1e-2 * torch.randn(dims["E"], device="cuda")
            if kind != "random":
                expert_bias_E = expert_bias_E.round(decimals=1)
        return [scores_TE, expert_bias_E], [None]

    def unsupported_inputs(self, backend):
        (scores_TE, _), _ = self.make_inputs(self.CASES[0])
        expert_bias_E = torch.zeros(scores_TE.shape[1], device="cuda")
        return [
            [scores_TE.bfloat16(), expert_bias_E],
            [scores_TE.t().contiguous().t(), expert_bias_E],
            [scores_TE, expert_bias_E.double()],
            [scores_TE, expert_bias_E[None]],
        ]

    def torchtitan_reference(self):
        from torchtitan.models.common.moe import moe

        if not hasattr(moe, "_topk_experts"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(moe._topk_experts)

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _topk_experts runs the default backend (triton) inside
        # override_kernels, with the arguments it passes. The reference runs
        # eager: torch.compile returns the experts in another column order.
        try:
            from torchtitan.models.common.moe.moe import _topk_experts
        except ImportError:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels

        case = self.CASES[0]
        primals, tangents = self.make_inputs(case)
        kw = self.scalars(case)
        triton = op._triton_moe_router_topk
        with mock.patch.object(op, "_triton_moe_router_topk", wraps=triton) as spy:
            with override_kernels({"moe_router_topk": KERNEL}):
                got = forward_backward(_topk_experts, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(inspect.unwrap(_topk_experts), primals, tangents, **kw),
        )

    def test_column_order(self):
        # torch.topk(sorted=False) on CUDA: ties at the k-th value toward the
        # smaller index; ids above it in ascending order, then the ties.
        # torch.sort ranks -0.0 with +0.0, topk below it: no special scores.
        for case in self.CASES:
            if case[3] == "special":
                continue
            with self.subTest(case=case):
                (scores_TE, expert_bias_E), _ = self.make_inputs(case)
                got_TK = op.native_moe_router_topk(
                    scores_TE, expert_bias_E, **self.scalars(case)
                )
                want_TK = _expected_ids(scores_TE, expert_bias_E, case[1]["K"])
                self.assertTrue(torch.equal(got_TK, want_TK))


if __name__ == "__main__":
    unittest.main()
