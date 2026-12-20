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
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # Routers score in fp32.
        return (num_tokens, dims["K"], torch.float32)

    def make_inputs(self, case, seed=0):
        num_tokens, top_k, dtype = case
        torch.manual_seed(seed)
        ids_TK = torch.randint(0, 256, (num_tokens, top_k), device="cuda")
        scores_TK = torch.rand(num_tokens, top_k, device="cuda").to(dtype)
        padding_mask_T = torch.rand(num_tokens, device="cuda") < 0.25
        grad_scores = torch.randn(num_tokens, top_k, device="cuda").to(dtype)
        primals = [ids_TK, scores_TK.requires_grad_(True), padding_mask_T]
        return primals, [None, grad_scores]  # the ids take no gradient

    def unsupported_inputs(self, backend):
        (ids_TK, scores_TK, padding_mask_T), _ = self.make_inputs(CASES[0])
        return [
            [ids_TK.int(), scores_TK, padding_mask_T],
            [ids_TK, scores_TK.half(), padding_mask_T],
            [ids_TK, scores_TK, padding_mask_T.to(torch.uint8)],
            [ids_TK.t().contiguous().t(), scores_TK, padding_mask_T],
            [ids_TK, scores_TK.t().contiguous().t(), padding_mask_T],
            [ids_TK, scores_TK, padding_mask_T[:-1]],
            [ids_TK.cpu(), scores_TK.cpu(), padding_mask_T.cpu()],
        ]

    def test_triton_misaligned_inputs(self):
        # Tensors one element into their storage, not 16-byte aligned, take
        # Triton's JITFunction launch; aligned ones launch the kernel compiled
        # for them. Alternate the two: neither may run the other's kernel.
        (ids_TK, scores_TK, padding_mask_T), (_, grad_TK) = self.make_inputs(CASES[0])

        def shifted(t):
            out = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
            return out[1:].view(t.shape).copy_(t)

        scores_TK = scores_TK.detach()
        for name, primals, tangents in [
            ("aligned", [ids_TK, scores_TK, padding_mask_T], [None, grad_TK]),
            ("ids", [shifted(ids_TK), scores_TK, padding_mask_T], [None, grad_TK]),
            ("aligned", [ids_TK, scores_TK, padding_mask_T], [None, grad_TK]),
            ("scores", [ids_TK, shifted(scores_TK), padding_mask_T], [None, grad_TK]),
            ("gradient", [ids_TK, scores_TK, padding_mask_T], [None, shifted(grad_TK)]),
            ("mask", [ids_TK, scores_TK, shifted(padding_mask_T)], [None, grad_TK]),
        ]:
            primals[1] = primals[1].requires_grad_(True)
            with self.subTest(name):
                self.assert_bitwise(
                    forward_backward(self._op, primals, tangents, backend="triton"),
                    forward_backward(self.NATIVE, primals, tangents),
                )

    def test_triton_saves_only_the_mask(self):
        # The backward reads only the padding mask, as native's does: the
        # [T, K] inputs and outputs must not stay alive for it.
        (ids_TK, scores_TK, padding_mask_T), _ = self.make_inputs(CASES[0])
        _, out_TK = op.mask_padded_routes(
            ids_TK, scores_TK, padding_mask_T, backend="triton"
        )
        saved = out_TK.grad_fn.saved_tensors
        self.assertEqual([t.data_ptr() for t in saved], [padding_mask_T.data_ptr()])

    def torchtitan_reference(self):
        from torchtitan.models.common.dist_moe.routed_experts import _mask_padded_routes

        return inspect.unwrap(_mask_padded_routes)


if __name__ == "__main__":
    unittest.main()
