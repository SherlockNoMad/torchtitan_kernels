# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_residual``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import muse_spark_residual as op
from torchtitan_kernels.kernels.inductor_triton.muse_spark_residual import REGION

# Muse Spark 816B-A42B's residual gate config.
TEMPERATURE = 0.3
EPS = 1e-3

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class _CallMethod(torch.nn.Module):
    """Runs ``method(module, ...)``, so ``functional_call`` can swap the module's tensors."""

    def __init__(self, module, method):
        super().__init__()
        self.module = module
        self.method = method

    def forward(self, *args):
        return self.method(self.module, *args)


class TestMuseSparkResidual(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_spark_residual)
    NATIVE = staticmethod(op.native_muse_spark_residual)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # gate_D

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        dim = dims["D"]
        torch.manual_seed(seed)
        stream_TD = torch.randn(num_tokens, dim, device="cuda")
        branch_TD = torch.randn(num_tokens, dim, device="cuda", dtype=torch.bfloat16)
        # torchtitan initializes the gate to temperature * logit(target beta), with
        # target beta = 1 / (2 * (layer_id + 1)); spread it over the layers' range.
        target_beta_D = torch.empty(dim, device="cuda").uniform_(0.01, 0.5)
        gate_D = TEMPERATURE * torch.log(target_beta_D / (1.0 - target_beta_D))
        gate_D += 0.1 * torch.randn(dim, device="cuda")
        gate_D[::97] = 2.5  # alpha ** 2 below eps: the clamp binds
        primals = [
            stream_TD.requires_grad_(True),
            branch_TD.requires_grad_(True),
            gate_D.bfloat16().requires_grad_(True),
        ]
        return primals, [torch.randn(num_tokens, dim, device="cuda")]

    def scalars(self, case):
        return {"temperature": TEMPERATURE, "eps": EPS}

    def torchtitan_reference(self):
        from torchtitan.models.muse_spark.model import (
            MuseSparkNormPreservingResidualConnection as Residual,
        )

        forward = inspect.unwrap(Residual.forward)

        def reference(stream_TD, branch_TD, gate_D, *, temperature, eps):
            with torch.device("cuda"):
                residual = Residual.Config(
                    dim=gate_D.shape[0], temperature=temperature, eps=eps
                ).build()
            return torch.func.functional_call(
                _CallMethod(residual, forward),
                {"module.gate": gate_D},
                (stream_TD, branch_TD),
            )

        return reference

    def unsupported_inputs(self, backend):
        (stream_TD, branch_TD, gate_D), _ = self.make_inputs((64, {"D": 128}))
        return [
            [stream_TD.bfloat16(), branch_TD, gate_D],
            [stream_TD.t().contiguous().t(), branch_TD, gate_D],  # column-major
            # Inductor compiles each symbolic size as >= 2.
            [stream_TD[:1], branch_TD[:1], gate_D],
        ]

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: the gate's gradient sums over tokens in Inductor's
        # order. The output and the stream and branch gradients are bitwise;
        # the gate gradient agrees to bf16 rounding.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got = forward_backward(
                    op.muse_spark_residual,
                    primals,
                    tangents,
                    backend="inductor_triton",
                    **kw,
                )
                want = forward_backward(
                    op.native_muse_spark_residual, primals, tangents, **kw
                )
                *exact_got, gate_got = got
                *exact_want, gate_want = want
                self.assert_bitwise(exact_got, exact_want)
                torch.testing.assert_close(gate_got, gate_want)


if __name__ == "__main__":
    unittest.main()
