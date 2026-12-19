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
        # A bf16 stream, a column-major stream, and D % 4 != 0.
        return [
            [stream_TD.bfloat16(), branch_TD, gate_D],
            [stream_TD.t().contiguous().t(), branch_TD, gate_D],
            self.make_inputs((129, {"D": 8190}))[0],
        ]

    def test_triton_edge_inputs(self):
        # One token.
        primals, tangents = self.make_inputs((1, CASES[0][1]))
        kw = self.scalars(CASES[0])
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(op.native_muse_spark_residual, primals, tangents, **kw),
        )

    def test_triton_clamp_bound(self):
        # ATen's clamp backward passes no gradient where alpha ** 2 equals
        # eps. With eps = 0 that is every gate whose sigmoid(-gate /
        # temperature) is 0 in fp32 (above about 26.6 at temperature 0.3),
        # where the sqrt's gradient is infinite.
        primals, tangents = self.make_inputs(CASES[0])
        with torch.no_grad():
            primals[2][::7] = 30.0
        kw = {"temperature": TEMPERATURE, "eps": 0.0}
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(op.native_muse_spark_residual, primals, tangents, **kw),
        )


if __name__ == "__main__":
    unittest.main()
