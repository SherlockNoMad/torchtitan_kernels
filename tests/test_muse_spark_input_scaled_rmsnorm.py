# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_input_scaled_rmsnorm``."""

import inspect
import types
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import muse_spark_input_scaled_rmsnorm as op

# (num_tokens, dims): every use's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestMuseSparkInputScaledRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_spark_input_scaled_rmsnorm)
    NATIVE = staticmethod(op.native_muse_spark_input_scaled_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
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
        # fp32, column-major, D % 8 != 0, and an x_TD 8 bytes past alignment.
        num_tokens, dim = x_TD.shape
        unaligned_TD = x_TD.flatten()[4 : 4 + (num_tokens - 1) * dim]
        return [
            [x_TD.float(), weight_D.float()],
            [x_TD.t().contiguous().t(), weight_D],
            [x_TD[:, :-4].contiguous(), weight_D[:-4]],
            [unaligned_TD.view(num_tokens - 1, dim), weight_D],
        ]

    def test_triton_edge_inputs(self):
        # The rank's routed experts got no tokens: empty outputs and a +0
        # weight gradient.
        (x_TD, weight_D), (grad_TD,) = self.make_inputs(CASES[0])
        primals, tangents = [x_TD[:0], weight_D], [grad_TD[:0]]
        kw = self.scalars(CASES[0])
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(
                op.native_muse_spark_input_scaled_rmsnorm, primals, tangents, **kw
            ),
        )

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
