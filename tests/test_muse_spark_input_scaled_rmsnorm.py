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

from contract import OpContract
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
