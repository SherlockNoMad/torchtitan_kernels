# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.residual_sum_and_rmsnorm``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import residual_sum_and_rmsnorm as op
from torchtitan_kernels.kernels.inductor_triton.residual_sum_and_rmsnorm import REGION

# (num_tokens, model): every model's dims at a few token counts.
CASES = [(t, model) for model in op.MODEL_DIMS for t in (256, 129, 2)]

# The ffn_norm eps of each model's flavors.
_EPS = {
    "Llama 3": 1e-5,
    "Qwen3": 1e-6,
    "DeepSeek-V3": 1e-6,
    "Kimi K2.7": 1e-5,
    "gpt-oss": 1e-5,
}


class TestResidualSumAndRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.residual_sum_and_rmsnorm)
    NATIVE = staticmethod(op.native_residual_sum_and_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model)

    def make_inputs(self, case, seed=0):
        num_tokens, model = case
        dim = op.MODEL_DIMS[model]["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        residual_TD = torch.randn(num_tokens, dim, **kw).requires_grad_(True)
        delta_TD = torch.randn(num_tokens, dim, **kw).requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_D = (1.0 + 0.1 * torch.randn(dim, **kw)).requires_grad_(True)
        tangents = [torch.randn(num_tokens, dim, **kw) for _ in range(2)]
        return [residual_TD, delta_TD, weight_D], tangents

    def scalars(self, case):
        return {"eps": _EPS[case[1].rsplit(" ", 1)[0]]}

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: the norm's sums add in Inductor's order. The residual
        # sum is bitwise; the normed output and the gradients agree to bf16
        # rounding, relative to each one's largest entry (the input gradients
        # cancel near 0).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got = forward_backward(
                    op.residual_sum_and_rmsnorm,
                    primals,
                    tangents,
                    backend="inductor_triton",
                    **kw,
                )
                want = forward_backward(
                    op.native_residual_sum_and_rmsnorm, primals, tangents, **kw
                )
                self.assertTrue(torch.equal(got[0], want[0]))
                for g, w in zip(got, want, strict=True):
                    atol = 2**-8 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=2**-6, atol=atol)

    def test_int64_indexing(self):
        # Shapes only: meta tensors. [T, D] tensors of 2^31 elements or more
        # run the int64-indexed copy of their eps and D (D symbolic for a D
        # no model uses).
        kw = dict(device="meta", dtype=torch.bfloat16)
        for num_tokens, dim, eps, name in [
            (2**12, 4096, 1e-5, "bf16_eps5_4096"),
            (2**12, 100, 1e-6, "bf16_eps6_dynamic"),
            (2**18, 8192, 1e-5, "bf16_eps5_8192_int64_indexing"),
            (2**20, 2048, 1e-6, "bf16_eps6_2048_int64_indexing"),
            (2**21, 1024, 1e-6, "bf16_eps6_1024_int64_indexing"),
            (2**22, 1000, 1e-5, "bf16_eps5_dynamic_int64_indexing"),
        ]:
            primals = [
                torch.empty(num_tokens, dim, **kw),
                torch.empty(num_tokens, dim, **kw),
                torch.empty(dim, **kw),
            ]
            with self.subTest(num_tokens=num_tokens, dim=dim):
                self.assertEqual(REGION.specialization(primals, eps=eps), name)

    def torchtitan_reference(self):
        from torchtitan.models.common.nn_modules import RMSNorm
        from torchtitan.models.common.norm import residual_sum_and_norm

        reference_fn = inspect.unwrap(residual_sum_and_norm)

        def reference(residual_TD, delta_TD, weight_D, *, eps):
            holder = torch.nn.Module()
            with torch.device("cuda"):
                holder.norm = RMSNorm.Config(
                    normalized_shape=residual_TD.shape[-1], eps=eps
                ).build()
            # functional_call runs the region with the test's weight in the norm.
            holder.forward = lambda residual, delta: reference_fn(
                residual, delta, holder.norm
            )
            return torch.func.functional_call(
                holder, {"norm.weight": weight_D}, (residual_TD, delta_TD)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
