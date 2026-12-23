# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.moe_sort_routes_by_expert``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import moe_sort_routes_by_expert as op

KERNEL = (
    "torchtitan_kernels.interfaces.moe_sort_routes_by_expert.moe_sort_routes_by_expert"
)

# (num_tokens, dims): every model's dims at a few token counts; then D <= 32
# (the gather's backward sums in float32 there) and D = 33 (it rounds after
# each add), more experts than int16 holds
# (int64 sort keys), ids with repeats within a token (ties by route), and
# padding tokens' ids -1 (negative int16 sort keys); then past 8192 routes
# (the triton backend's counting sort): uint8 and int16 keys over several
# count blocks, and more experts than its exact buckets (ids past 2044).
CASES = [
    (t, dims)
    for dims in {tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values()
    for t in (256, 129, 2)
] + [
    (300, {"D": 32, "K": 4, "E": 8}),
    (77, {"D": 33, "K": 3, "E": 5}),
    (64, {"D": 64, "K": 2, "E": 40000}),
    (200, {"D": 128, "K": 8, "E": 6, "repeats": True}),
    (200, {"D": 128, "K": 8, "E": 300, "repeats": True, "padding": True}),
    (1100, {"D": 64, "K": 8, "E": 512, "padding": True}),
    (1100, {"D": 33, "K": 8, "E": 200, "repeats": True}),
    (300, {"D": 64, "K": 32, "E": 3000, "repeats": True, "padding": True}),
]


class TestMoeSortRoutesByExpert(OpContract, unittest.TestCase):
    OP = staticmethod(op.moe_sort_routes_by_expert)
    NATIVE = staticmethod(op.native_moe_sort_routes_by_expert)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def scalars(self, case):
        return {"expert_ids_sort_dtype": op.expert_ids_sort_dtype(case[1]["E"])}

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        d, k, e = dims["D"], dims["K"], dims["E"]
        torch.manual_seed(seed)
        x_TD = torch.randn(num_tokens, d, device="cuda", dtype=torch.bfloat16)
        if dims.get("repeats"):
            ids_TK = torch.randint(0, e, (num_tokens, k), device="cuda")
        else:
            # A router's top-k: distinct experts per token.
            ids_TK = torch.rand(num_tokens, e, device="cuda").topk(k, dim=-1).indices
        if dims.get("padding"):
            ids_TK[torch.rand(num_tokens, device="cuda") < 0.25] = -1
        grad_ND = torch.randn(num_tokens * k, d, device="cuda", dtype=torch.bfloat16)
        return [x_TD.requires_grad_(True), ids_TK], [grad_ND, None]

    def unsupported_inputs(self, backend):
        (x_TD, ids_TK), _ = self.make_inputs(self.CASES[0])
        return [
            [x_TD.double(), ids_TK],
            [x_TD, ids_TK.int()],
            [x_TD, ids_TK.t().contiguous().t()],
            [x_TD.t().contiguous().t(), ids_TK],
            [x_TD[:, :1], ids_TK],  # D = 1: ATen's stride-1 index_put
        ]

    def _first_tokens(self, primals, tangents, k):
        # The output gradient's rows follow the batch's expert-sorted order:
        # give the first k tokens' routes the same gradients, in their own
        # batch's sorted order.
        (x_TD, ids_TK), (grad_ND, _) = primals, tangents
        grad_route_ND = torch.empty_like(grad_ND)
        grad_route_ND[torch.argsort(ids_TK.view(-1), stable=True)] = grad_ND
        alone_ids_TK = ids_TK[:k].clone()
        alone_order_N = torch.argsort(alone_ids_TK.view(-1), stable=True)
        alone_grad_ND = grad_route_ND[: alone_ids_TK.numel()][alone_order_N]
        return [self.slice_tokens([x_TD], k)[0], alone_ids_TK], [alone_grad_ND, None]

    def _token_results(self, primals, results):
        # The rows are in expert-sorted order over the whole batch; a token's
        # are its K rows back in route order.
        routed_ND, row_of_route_N, *grads = results
        rows_TKD = routed_ND[row_of_route_N].unflatten(0, (-1, primals[1].shape[1]))
        return [rows_TKD, *grads]

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _sort_routes_by_expert runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.common.moe.token_dispatcher import _sort_routes_by_expert

        primals, tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        triton = op._triton_moe_sort_routes_by_expert
        with mock.patch.object(
            op, "_triton_moe_sort_routes_by_expert", wraps=triton
        ) as spy:
            with override_kernels({"moe_sort_routes_by_expert": KERNEL}):
                got = forward_backward(_sort_routes_by_expert, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                inspect.unwrap(_sort_routes_by_expert), primals, tangents, **kw
            ),
        )

    def torchtitan_reference(self):
        from torchtitan.models.common.moe import token_dispatcher

        if not hasattr(token_dispatcher, "_sort_routes_by_expert"):
            return None  # torchtitan without the kernel override point
        return inspect.unwrap(token_dispatcher._sort_routes_by_expert)

    def test_gradient_order(self):
        # x_TD's gradient adds a token's K rows in ascending row order from
        # zero, rounding to bf16 after each add; for D <= 32, in float32 and
        # rounding once.
        for case in [
            (129, {"D": 64, "K": 8, "E": 16}),
            (129, {"D": 32, "K": 8, "E": 16}),
        ]:
            with self.subTest(case=case):
                (x_TD, ids_TK), (grad_ND, _) = self.make_inputs(case)
                kw = self.scalars(case)
                routed_ND, row_of_route_N, grad_x_TD = forward_backward(
                    op.native_moe_sort_routes_by_expert,
                    [x_TD, ids_TK],
                    [grad_ND, None],
                    **kw,
                )
                rows_TK = row_of_route_N.view(ids_TK.shape).sort(dim=-1).values
                want_TD = torch.zeros_like(grad_x_TD, dtype=torch.float32)
                for k in range(rows_TK.shape[1]):
                    want_TD = want_TD + grad_ND[rows_TK[:, k]].float()
                    if case[1]["D"] > 32:
                        want_TD = want_TD.bfloat16().float()
                self.assert_bitwise([grad_x_TD], [want_TD.bfloat16()])


if __name__ == "__main__":
    unittest.main()
