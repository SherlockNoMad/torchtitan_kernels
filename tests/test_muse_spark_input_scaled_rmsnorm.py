# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_input_scaled_rmsnorm``."""

import inspect
import types
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import muse_spark_input_scaled_rmsnorm as op
from torchtitan_kernels.kernels.inductor_triton.muse_spark_input_scaled_rmsnorm import (
    REGION,
)

# (num_tokens, dims): every use's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestMuseSparkInputScaledRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_spark_input_scaled_rmsnorm)
    NATIVE = staticmethod(op.native_muse_spark_input_scaled_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        x_TD = torch.randn(num_tokens, dims["D"], **kw).requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16. It is
        # stored minus gain_center, zero-initialized.
        weight_D = (0.1 * torch.randn(dims["D"], **kw)).requires_grad_(True)
        return [x_TD, weight_D], [torch.randn(num_tokens, dims["D"], **kw)]

    def scalars(self, case):
        return {"gain_center": 1.0, "eps": 1e-8}  # both uses in Muse Spark 816B-A42B

    def unsupported_inputs(self, backend):
        x_TD, weight_D = self.make_inputs(CASES[0])[0]
        unsupported = [
            [x_TD.float(), weight_D.float()],
            [x_TD.t().contiguous().t(), weight_D],  # column-major
        ]
        if backend == "triton":  # runs native on inputs its kernels don't take
            return []
        # Inductor compiles each symbolic size as >= 2.
        return unsupported + [[x_TD[:1], weight_D]]

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too.
        (x_TD, weight_D), (grad_TD,) = self.make_inputs(CASES[0])
        num_tokens, dim = x_TD.shape
        unaligned_TD = x_TD.flatten()[4 : 4 + (num_tokens - 1) * dim]
        native = op.native_muse_spark_input_scaled_rmsnorm
        kw = self.scalars(CASES[0])
        for name, primals, tangents, uses_native in [
            ("model case", [x_TD, weight_D], [grad_TD], False),
            # The rank's routed experts got no tokens: empty outputs and a +0
            # weight gradient.
            ("zero rows", [x_TD[:0], weight_D], [grad_TD[:0]], False),
            ("fp32", [x_TD.float(), weight_D.float()], [grad_TD.float()], True),
            ("column-major", [x_TD.t().contiguous().t(), weight_D], [grad_TD], True),
            (
                "D % 8 != 0",
                [x_TD[:, :-4].contiguous(), weight_D[:-4]],
                [grad_TD[:, :-4]],
                True,
            ),
            (
                "8-byte offset",
                [unaligned_TD.view(num_tokens - 1, dim), weight_D],
                [grad_TD[1:]],
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_muse_spark_input_scaled_rmsnorm", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. From 2^31 / D rows the [T, D] tensors
        # span 2^31 elements, past the int32 guards.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            x_TD = torch.empty(2**31 // dims["D"], dims["D"], **kw)
            weight_D = torch.empty(dims["D"], **kw)
            with self.subTest(dims=dims):
                spec = REGION.specialization([x_TD, weight_D], **self.scalars(None))
                self.assertEqual(spec, f"bf16_{dims['D']}_int64_indexing")

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's sums (each row's mean over D, the weight
        # gradient over rows) add in their own order. Each result agrees to a
        # bf16 ulp, or to fp32 rounding relative to its largest entry.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got = forward_backward(
                    self._op, primals, tangents, backend="inductor_triton", **kw
                )
                want = forward_backward(self.NATIVE, primals, tangents, **kw)
                for g, w in zip(got, want, strict=True):
                    atol = 1e-5 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=2**-7, atol=atol)

    def torchtitan_reference(self):
        from torchtitan.models.muse_spark.model import MuseSparkRMSNormWithInputScale

        forward = inspect.unwrap(MuseSparkRMSNormWithInputScale.forward)

        def reference(x_TD, weight_D, *, gain_center, eps):
            with torch.device("cuda"):
                norm = MuseSparkRMSNormWithInputScale.Config(
                    normalized_shape=x_TD.shape[-1], eps=eps, gain_center=gain_center
                ).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(norm, {"weight": weight_D}, (x_TD,))

        return reference


if __name__ == "__main__":
    unittest.main()
