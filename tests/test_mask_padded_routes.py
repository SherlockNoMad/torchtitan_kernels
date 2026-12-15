# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mask_padded_routes``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import mask_padded_routes as op
from torchtitan_kernels.kernels.inductor_triton.mask_padded_routes import recipe, REGION

# (num_tokens, top_k, score dtype): every model's dims at a few token counts,
# with fp32 scores (the routers score in fp32) and bf16, then top-1 and a top-k
# no model uses.
CASES = [
    (t, k, dtype)
    for k in dict.fromkeys(d["K"] for d in op.MODEL_DIMS.values())
    for t in (256, 129, 2)
    for dtype in (torch.float32, torch.bfloat16)
] + [(4096, 1, torch.float32), (2, 22, torch.float32)]


class TestMaskPaddedRoutes(OpContract, unittest.TestCase):
    OP = staticmethod(op.mask_padded_routes)
    NATIVE = staticmethod(op.native_mask_padded_routes)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, top_k, dtype = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens, top_k=top_k, score_dtype=dtype
        )
        grad_scores = torch.randn(num_tokens, top_k, device="cuda").to(dtype)
        return primals, [None, grad_scores]  # the ids take no gradient

    def torchtitan_reference(self):
        from torchtitan.models.common.dist_moe.routed_experts import _mask_padded_routes

        return inspect.unwrap(_mask_padded_routes)

    def unsupported_inputs(self, backend):
        ids, scores, mask = self.make_inputs(CASES[0])[0]
        return [
            [ids.int(), scores, mask],  # int32 ids
            [ids, scores.detach().half(), mask],  # fp16 scores
            [ids, scores, mask.to(torch.uint8)],  # uint8 mask
        ]

    def test_scores_without_grad(self):
        # Routes from a no-grad router: same outputs, nothing requires grad.
        ids, scores, mask = self.make_inputs(CASES[0])[0]
        got = op.mask_padded_routes(ids, scores.detach(), mask)
        self.assertFalse(any(t.requires_grad for t in got))
        self.assert_bitwise(
            got, op.native_mask_padded_routes(ids, scores.detach(), mask)
        )

    def test_ids_are_not_differentiable(self):
        primals, tangents = self.make_inputs(CASES[0])
        ids_TK, scores_TK = op.mask_padded_routes(*primals)
        self.assertFalse(ids_TK.requires_grad)
        self.assertTrue(scores_TK.requires_grad)
        self.assert_bitwise(
            forward_backward(op.mask_padded_routes, primals, tangents),
            forward_backward(op.native_mask_padded_routes, primals, tangents),
        )


if __name__ == "__main__":
    unittest.main()
