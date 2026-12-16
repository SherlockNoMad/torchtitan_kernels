# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.offset_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import offset_rmsnorm as op
from torchtitan_kernels.kernels.inductor_triton.offset_rmsnorm import recipe, REGION

# (num_tokens, use): every use's dims at a few token counts.
CASES = [(t, use) for use in op.MODEL_DIMS for t in (256, 129, 2)]


class TestOffsetRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.offset_rmsnorm)
    NATIVE = staticmethod(op.native_offset_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model)

    def make_inputs(self, case, seed=0):
        num_tokens, use = case
        dims = op.MODEL_DIMS[use]
        torch.manual_seed(seed)
        x_TD, weight_D = recipe.make_primals(
            num_tokens=num_tokens,
            num_heads=dims.get("H"),
            dim=dims["D"],
            layout=recipe.layout(use),
        )
        tangent = torch.randn(x_TD.shape, device="cuda", dtype=torch.bfloat16)
        return [x_TD, weight_D], [tangent]

    def scalars(self, case):
        return {"eps": 1e-6}  # every OffsetRMSNorm in torchtitan's flavors

    def test_native_not_batch_invariant(self):
        # Why native claims no batch invariance; the contract's splits at the
        # production token counts happen to agree. At D 8192 the first k of 32
        # tokens alone get a different input gradient than in the batch for
        # some k (10 to 15 on GB300): the reduction schedule changes with the
        # number of rows.
        case = (32, "Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm")
        (x_TD, weight_D), tangents = self.make_inputs(case)
        kw = self.scalars(case)
        out_TD, grad_x_TD, _ = forward_backward(
            self._op, [x_TD, weight_D], tangents, **kw
        )
        mismatched = []
        for k in range(2, 32):
            [alone_x_TD] = self.slice_tokens([x_TD], k)
            alone_out_TD, alone_grad_x_TD, _ = forward_backward(
                self._op, [alone_x_TD, weight_D], self.slice_tokens(tangents, k), **kw
            )
            if not (
                torch.equal(alone_out_TD, out_TD[:k])
                and torch.equal(alone_grad_x_TD, grad_x_TD[:k])
            ):
                mismatched.append(k)
        self.assertTrue(mismatched)

    def slice_tokens(self, tensors, k):
        # The first k tokens with the same strides: a k-token batch's view of
        # its projection (the query half, the indexer's query columns), which
        # runs the same specialization. A dense copy would run another one,
        # whose tuned reductions add in another order.
        return [
            torch.empty_strided(
                (k, *t.shape[1:]), t.stride(), dtype=t.dtype, device=t.device
            ).copy_(t[:k])
            if isinstance(t, torch.Tensor)
            else t
            for t in tensors
        ]

    def unsupported_inputs(self, backend):
        x_TD, weight_D = self.make_inputs((64, "Qwen3.5 4B q_norm"))[0]
        dense_TD = torch.randn(64, 2560, device="cuda", dtype=torch.bfloat16)
        return [
            [x_TD.float(), weight_D.float()],
            [dense_TD.t().contiguous().t(), weight_D[:1].expand(2560)],
            # Inductor compiles each symbolic size as >= 2.
            [x_TD[:1], weight_D],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors at 1M tokens. 2^31 elements or more
        # overflow the int32 specializations' indexing, a guard they check, so
        # the int64 ones run.
        kw = dict(device="meta", dtype=torch.bfloat16)
        weight_256 = torch.empty(256, **kw)
        flat_dims = {
            dims["D"]
            for use, dims in op.MODEL_DIMS.items()
            if recipe.layout(use) == "flat" and 2**20 * dims["D"] >= 2**31
        }
        for primals, name in [
            *(
                ([torch.empty(2**20, d, **kw), torch.empty(d, **kw)], f"flat_{d}")
                for d in sorted(flat_dims)
            ),
            ([torch.empty(2**20, 16, 256, **kw), weight_256], "heads_256"),
            (
                [torch.empty(2**20, 64, 512, **kw)[..., :256], weight_256],
                "gated_query_256",
            ),
        ]:
            self.assertEqual(
                REGION.specialization(primals, eps=1e-6), f"bf16_{name}_int64_indexing"
            )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's reductions add in their own order. Outputs
        # and gradients agree to bf16 rounding of those sums.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                torch.testing.assert_close(
                    forward_backward(
                        op.offset_rmsnorm,
                        primals,
                        tangents,
                        backend="inductor_triton",
                        **kw,
                    ),
                    forward_backward(op.native_offset_rmsnorm, primals, tangents, **kw),
                )

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.model import OffsetRMSNorm

        forward = inspect.unwrap(OffsetRMSNorm.forward)

        def reference(x_TD, weight_D, *, eps):
            with torch.device("cuda"):
                norm = OffsetRMSNorm.Config(dim=x_TD.shape[-1], eps=eps).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(norm, {"weight": weight_D}, (x_TD,))

        return reference


if __name__ == "__main__":
    unittest.main()
