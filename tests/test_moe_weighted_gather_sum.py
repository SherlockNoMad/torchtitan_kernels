# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.moe_weighted_gather_sum``."""

import functools
import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import moe_weighted_gather_sum as op

KERNEL = "torchtitan_kernels.interfaces.moe_weighted_gather_sum.moe_weighted_gather_sum"

# (num_tokens, D, K, dtype of the expert outputs and the output): every
# model's dims at a few token counts (the triton kernels take 16 routes or
# more), then fp32 activations (training without bf16 mixed precision) and
# dims no model uses.
CASES = [
    (t, d, k, torch.bfloat16)
    for d, k in dict.fromkeys((dims["D"], dims["K"]) for dims in op.MODEL_DIMS.values())
    for t in (256, 129, 8)
] + [(129, 2048, 8, torch.float32), (64, 136, 3, torch.bfloat16)]


def _positional(fn):
    """``fn`` with the tensors it takes by keyword as positional primals, as
    the contract passes them; the wrapper keeps ``fn``'s module and name."""

    @functools.wraps(fn)
    def call(routed_output_ND, topk_scores_TK, row_of_route_N, **kwargs):
        return fn(
            routed_output_ND,
            topk_scores_TK=topk_scores_TK,
            row_of_route_N=row_of_route_N,
            **kwargs,
        )

    return call


class TestMoEWeightedGatherSum(OpContract, unittest.TestCase):
    OP = staticmethod(_positional(op.moe_weighted_gather_sum))
    NATIVE = staticmethod(_positional(op.native_moe_weighted_gather_sum))
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims["D"], dims["K"], torch.bfloat16)

    def make_inputs(self, case, seed=0):
        num_tokens, dim, top_k, dtype = case
        torch.manual_seed(seed)
        # Routes sorted by expert, as the dispatcher sorts them: row_of_route_N
        # inverts a stable argsort of each token's K distinct expert ids.
        num_experts = 128
        expert_ids_TK = torch.rand(num_tokens, num_experts, device="cuda").topk(top_k)
        sorted_N = torch.argsort(expert_ids_TK.indices.view(-1), stable=True)
        row_of_route_N = torch.empty_like(sorted_N).scatter_(
            0, sorted_N, torch.arange(sorted_N.shape[0], device="cuda")
        )
        routed_output_ND = torch.randn(num_tokens * top_k, dim, device="cuda")
        topk_scores_TK = torch.rand(num_tokens, top_k, device="cuda")  # fp32
        primals = [
            routed_output_ND.to(dtype).requires_grad_(True),
            topk_scores_TK.requires_grad_(True),
            row_of_route_N,
        ]
        tangent = torch.randn(num_tokens, dim, device="cuda").to(dtype)
        return primals, [tangent]

    def scalars(self, case):
        return {"output_dtype": case[3]}

    def unsupported_inputs(self, backend):
        primals, _ = self.make_inputs((64, 2048, 8, torch.bfloat16))
        routed_output_ND, topk_scores_TK, row_of_route_N = primals
        wide_ND = torch.randn(512, 4096, device="cuda", dtype=torch.bfloat16)
        return [
            # Fewer than 16 routes: ATen sums the scores' gradient in another
            # order.
            self.make_inputs((2, 2880, 4, torch.bfloat16))[0],
            # D below 128 (Inkling 2's debug flavors), and not a multiple of 4.
            self.make_inputs((64, 64, 2, torch.bfloat16))[0],
            self.make_inputs((64, 130, 2, torch.bfloat16))[0],
            [routed_output_ND, topk_scores_TK.bfloat16(), row_of_route_N],
            [routed_output_ND, topk_scores_TK, row_of_route_N.int()],
            [wide_ND[:, :2048], topk_scores_TK, row_of_route_N],
            # fp16 expert outputs, and an output dtype that isn't theirs.
            [routed_output_ND.half(), topk_scores_TK, row_of_route_N],
        ]

    def test_triton_non_contiguous_grad(self):
        # The triton backward reads a contiguous copy of the output gradient:
        # native's bits don't depend on its layout.
        case = (256, 2048, 8, torch.bfloat16)
        primals, (grad_TD,) = self.make_inputs(case)
        grad_TD = grad_TD.t().contiguous().t()
        kw = self.scalars(case)
        self.assert_bitwise(
            forward_backward(self._op, primals, [grad_TD], backend="triton", **kw),
            forward_backward(type(self).NATIVE, primals, [grad_TD], **kw),
        )

    def test_triton_saves_no_output(self):
        # The backward reads only the inputs: the [T, D] output must not stay
        # alive for it.
        case = self.CASES[0]
        primals, _ = self.make_inputs(case)
        out_TD = self._op(*primals, backend="triton", **self.scalars(case))
        saved = out_TD.grad_fn.saved_tensors
        self.assertEqual([t.data_ptr() for t in saved], [p.data_ptr() for p in primals])

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _weighted_gather_sum runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.common.moe.token_dispatcher import _weighted_gather_sum

        # Some torchtitan trees have _weighted_gather_sum without
        # SherlockNoMad/torchtitan#2, so a reference alone doesn't mean the
        # override point is declared: @kernel_override wraps it
        # (functools.wraps sets __wrapped__).
        if not hasattr(_weighted_gather_sum, "__wrapped__"):
            self.skipTest("moe_weighted_gather_sum is not declared in this torchtitan")

        case = (256, 2048, 8, torch.bfloat16)
        primals, tangents = self.make_inputs(case)
        kw = self.scalars(case)
        triton = op._triton_moe_weighted_gather_sum
        with mock.patch.object(
            op, "_triton_moe_weighted_gather_sum", wraps=triton
        ) as spy:
            with override_kernels({"moe_weighted_gather_sum": KERNEL}):
                got = forward_backward(
                    _positional(_weighted_gather_sum), primals, tangents, **kw
                )
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                _positional(inspect.unwrap(_weighted_gather_sum)),
                primals,
                tangents,
                **kw,
            ),
        )

    def torchtitan_reference(self):
        try:
            from torchtitan.models.common.moe.token_dispatcher import (
                _weighted_gather_sum,
            )
        except ImportError:
            # Declared by SherlockNoMad/torchtitan#2, not yet on torchtitan's
            # kernel-override branch.
            return None
        return _positional(inspect.unwrap(_weighted_gather_sum))


if __name__ == "__main__":
    unittest.main()
