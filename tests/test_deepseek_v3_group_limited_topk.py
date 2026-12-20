# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.deepseek_v3_group_limited_topk``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import deepseek_v3_group_limited_topk as op

KERNEL = "torchtitan_kernels.interfaces.deepseek_v3_group_limited_topk.deepseek_v3_group_limited_topk"

# (num_tokens, dims, with bias, scores): every model's dims at a few token
# counts, with and without the bias; then scores on a coarse grid ("tied"), so
# groups and experts tie; scores of signed zeros, infinities, NaN and
# denormals ("special"); and dims no model uses.
CASES = (
    [
        (t, dims, bias, "random")
        for dims in op.MODEL_DIMS.values()
        for t in (256, 129, 2)
        for bias in (True, False)
    ]
    + [
        (t, dims, bias, kind)
        for dims in op.MODEL_DIMS.values()
        for t in (256, 7)
        for bias in (True, False)
        for kind in ("tied", "special")
    ]
    + [
        (300, {"E": 64, "G": 4, "L": 2, "K": 6}, True, "random"),
        (300, {"E": 16, "G": 8, "L": 8, "K": 16}, False, "tied"),
        (4096, {"E": 6, "G": 3, "L": 1, "K": 1}, False, "special"),
    ]
)


def _expected_ids(scores_TE, expert_bias_E, dims):
    """The documented selection and column order, from stable sorts."""
    g, l, k = dims["G"], dims["L"], dims["K"]
    s_TE = scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
    s_TGP = s_TE.unflatten(-1, (g, -1))
    group_TG = s_TGP.topk(2, dim=-1).values.sum(-1)
    # Ties toward the smaller index: a stable sort by descending score.
    kept_TL = torch.sort(group_TG, dim=-1, descending=True, stable=True).indices[:, :l]
    dropped_TG = torch.ones_like(group_TG, dtype=torch.bool).scatter_(
        -1, kept_TL, False
    )
    s_TE = s_TGP.masked_fill(dropped_TG.unsqueeze(-1), float("-inf")).flatten(-2)
    picked_TK = torch.sort(s_TE, dim=-1, descending=True, stable=True).indices[:, :k]
    kth_T1 = s_TE.gather(-1, picked_TK).min(-1, keepdim=True).values
    # Above the k-th value in ascending id, then the ids equal to it.
    ids_TK = picked_TK.sort(dim=-1).values
    rank_TK = torch.where(s_TE.gather(-1, ids_TK) > kth_T1, 0, 1)
    return ids_TK.gather(-1, torch.sort(rank_TK, dim=-1, stable=True).indices)


class TestDeepSeekV3GroupLimitedTopk(OpContract, unittest.TestCase):
    OP = staticmethod(op.deepseek_v3_group_limited_topk)
    NATIVE = staticmethod(op.native_deepseek_v3_group_limited_topk)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, True, "random")

    def scalars(self, case):
        dims = case[1]
        return {
            "num_expert_groups": dims["G"],
            "num_limited_groups": dims["L"],
            "top_k": dims["K"],
        }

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
        (scores_TE, expert_bias_E), _ = self.make_inputs(self.CASES[0])
        return [
            [scores_TE.bfloat16(), expert_bias_E],
            [scores_TE.t().contiguous().t(), expert_bias_E],
            [scores_TE, expert_bias_E.double()],
        ]

    def test_triton_rejects_more_than_64_limited_groups(self):
        # The kernel unrolls its loop over the L picked groups.
        (scores_TE, expert_bias_E), _ = self.make_inputs(
            (8, {"E": 256}, True, "random")
        )
        with self.assertRaises(ValueError):
            self.OP(
                scores_TE,
                expert_bias_E,
                num_expert_groups=128,
                num_limited_groups=65,
                top_k=6,
                backend="triton",
            )

    def torchtitan_reference(self):
        from torchtitan.models.deepseek_v3 import moe

        if not hasattr(moe, "_group_limited_topk"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(moe._group_limited_topk)

    def test_column_order(self):
        # torch.topk(sorted=False) on CUDA: ties at the k-th value toward the
        # smaller index; ids above it in ascending order, then the ties.
        # torch.sort ranks -0.0 with +0.0, topk below it: no special scores.
        for case in self.CASES:
            if case[3] == "special":
                continue
            with self.subTest(case=case):
                (scores_TE, expert_bias_E), _ = self.make_inputs(case)
                got_TK = op.native_deepseek_v3_group_limited_topk(
                    scores_TE, expert_bias_E, **self.scalars(case)
                )
                want_TK = _expected_ids(scores_TE, expert_bias_E, case[1])
                self.assertTrue(torch.equal(got_TK, want_TK))

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _group_limited_topk runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        try:
            from torchtitan.models.deepseek_v3.moe import _group_limited_topk
        except ImportError:  # torchtitan without SherlockNoMad/torchtitan#6
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels

        case = (256, op.MODEL_DIMS["DeepSeek V3 671B"], True, "random")
        (scores_TE, expert_bias_E), _ = self.make_inputs(case)
        kw = self.scalars(case)
        triton = op._triton_deepseek_v3_group_limited_topk
        with mock.patch.object(
            op, "_triton_deepseek_v3_group_limited_topk", wraps=triton
        ) as spy:
            with override_kernels({"deepseek_v3_group_limited_topk": KERNEL}):
                got = _group_limited_topk(scores_TE, expert_bias_E, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            [got], [inspect.unwrap(_group_limited_topk)(scores_TE, expert_bias_E, **kw)]
        )


if __name__ == "__main__":
    unittest.main()
