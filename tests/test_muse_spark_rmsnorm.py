# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import muse_spark_rmsnorm as op
from torchtitan_kernels.kernels.inductor_triton.muse_spark_rmsnorm import recipe, REGION

# (num_tokens, use, D or None for the use's own): every use's dims at a few
# token counts, then a D no model uses (the dynamic specializations). Each
# use's input dtype, weight, gain_center and eps are in recipe.USES:
# attention_norm and ffn_norm read the fp32 residual stream, the final norm
# reads it cast to bf16.
CASES = [(t, use, None) for use in op.MODEL_DIMS for t in (256, 129, 2)] + [
    (7, use, 40) for use in op.MODEL_DIMS
]


class TestMuseSparkRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_spark_rmsnorm)
    NATIVE = staticmethod(op.native_muse_spark_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, None)

    def make_inputs(self, case, seed=0):
        num_tokens, use, dim = case
        dim = op.MODEL_DIMS[use]["D"] if dim is None else dim
        torch.manual_seed(seed)
        primals = recipe.make_primals(num_tokens=num_tokens, use=use, dim=dim)
        tangent_TD = torch.randn_like(primals[0])
        return primals, [tangent_TD]

    def scalars(self, case):
        return recipe.case(case[0], case[1])["scalars"]

    def torchtitan_reference(self):
        from torchtitan.models.muse_spark.model import MuseSparkRMSNorm

        forward = inspect.unwrap(MuseSparkRMSNorm.forward)

        def reference(x_TD, weight_D, *, gain_center, eps):
            with torch.device("cuda"):
                norm = MuseSparkRMSNorm.Config(
                    normalized_shape=x_TD.shape[-1],
                    eps=eps,
                    elementwise_affine=weight_D is not None,
                    gain_center=gain_center,
                ).build()
            norm.forward = types.MethodType(forward, norm)
            params = {} if weight_D is None else {"weight": weight_D}
            return torch.func.functional_call(norm, params, (x_TD,))

        return reference

    def unsupported_inputs(self, backend):
        use = "Muse Spark 816B-A42B pre_expert_norm"
        x_TD, weight_D = self.make_inputs((64, use, None))[0]
        return [
            [x_TD.half(), weight_D],
            [x_TD, weight_D.float()],
            [x_TD.t().contiguous().t(), weight_D],  # column-major x
            # Inductor compiles each symbolic size as >= 2.
            [x_TD[:1], weight_D],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. 2^31 elements fail the int32
        # specializations' guards, so the use's int64 one runs, up to 1M
        # tokens; at another D (the dynamic one, int32 only) they raise.
        for use, (prefix, dtype, has_weight, _, _) in recipe.USES.items():
            use_dim = op.MODEL_DIMS[use]["D"]
            for num_tokens, dim, name in [
                (2**31 // use_dim - 1, use_dim, f"{prefix}_{use_dim}"),
                (2**31 // use_dim, use_dim, f"{prefix}_{use_dim}_int64_indexing"),
                (2**20, use_dim, f"{prefix}_{use_dim}_int64_indexing"),
                (2**19, 2048, prefix),
                (2**20, 2048, None),
            ]:
                with self.subTest(use=use, num_tokens=num_tokens, dim=dim):
                    primals = [
                        torch.empty(num_tokens, dim, device="meta", dtype=dtype),
                        torch.empty(dim, device="meta", dtype=torch.bfloat16)
                        if has_weight
                        else None,
                    ]
                    scalars = self.scalars((num_tokens, use, None))
                    if name is None:
                        with self.assertRaises(ValueError):
                            REGION.specialization(primals, **scalars)
                    else:
                        self.assertEqual(
                            REGION.specialization(primals, **scalars), name
                        )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's reductions (each row's mean square, the
        # weight gradient over rows) add in their own order. bf16 results
        # round the same fp32 values, so a few differ by one bf16 step.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got = forward_backward(
                    op.muse_spark_rmsnorm,
                    primals,
                    tangents,
                    backend="inductor_triton",
                    **kw,
                )
                want = forward_backward(
                    op.native_muse_spark_rmsnorm, primals, tangents, **kw
                )
                for g, w in zip(got, want, strict=True):
                    torch.testing.assert_close(g, w)


if __name__ == "__main__":
    unittest.main()
