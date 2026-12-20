# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.clamped_swiglu``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import clamped_swiglu as op
from torchtitan_kernels.kernels.inductor_triton.clamped_swiglu import REGION

# gpt-oss's activation config.
ALPHA = 1.702
LIMIT = 7.0

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestClampedSwiglu(OpContract, unittest.TestCase):
    OP = staticmethod(op.clamped_swiglu)
    NATIVE = staticmethod(op.native_clamped_swiglu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # Scaled so that a few percent of the values are clamped.
        gate_up_T2F = 3.5 * torch.randn(num_tokens, 2, dims["F"], **kw)
        tangent = torch.randn(num_tokens, dims["F"], **kw)
        return [gate_up_T2F.requires_grad_(True)], [tangent]

    def scalars(self, case):
        return {"alpha": ALPHA, "limit": LIMIT}

    def unsupported_inputs(self, backend):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        bad = [
            [torch.randn(64, 2, 128, **kw).half()],
            [torch.randn(64, 128, 2, **kw).transpose(1, 2)],  # gate and up interleaved
            [torch.randn(128, 2, 128, **kw)[::2]],  # rows not contiguous
        ]
        if backend == "inductor_triton":
            # Inductor compiles each symbolic size as >= 2.
            bad.append([torch.randn(1, 2, 128, **kw)])
        return bad

    def test_other_scalars_raise(self):
        # The kernel holds gpt-oss's alpha and limit as constants: another
        # value, or an int for a float, must not run it.
        primals, _ = self.make_inputs(CASES[0])
        for alpha, limit in [(1.0, LIMIT), (ALPHA, 7)]:
            with self.subTest(alpha=alpha, limit=limit):
                with self.assertRaisesRegex(ValueError, "scalar arguments"):
                    op.clamped_swiglu(
                        *primals, alpha=alpha, limit=limit, backend="inductor_triton"
                    )

    def test_triton_any_scalars_and_sizes(self):
        # The triton kernels take any alpha and limit (one compile per value)
        # and any T and F (T = 1 and F = 1 too): bitwise with native.
        for (num_tokens, hidden_dim), alpha, limit in [
            ((256, 2880), 1.0, 3.5),
            ((129, 2880), ALPHA, 7),
            ((1, 2880), ALPHA, LIMIT),
            ((7, 1), ALPHA, LIMIT),
            ((33, 1000), ALPHA, LIMIT),
        ]:
            with self.subTest(shape=(num_tokens, hidden_dim), alpha=alpha, limit=limit):
                primals, tangents = self.make_inputs((num_tokens, {"F": hidden_dim}))
                kw = dict(alpha=alpha, limit=limit)
                self.assert_bitwise(
                    forward_backward(
                        op.clamped_swiglu, primals, tangents, backend="triton", **kw
                    ),
                    forward_backward(op.native_clamped_swiglu, primals, tangents, **kw),
                )

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import (
            BinaryActivationFn,
            ClampedSwiGLU,
        )

        call = inspect.unwrap(BinaryActivationFn.__call__)

        def reference(gate_up_T2F, *, alpha, limit):
            activation = ClampedSwiGLU.Config(alpha=alpha, limit=limit).build()
            return call(activation, gate_up_T2F)

        return reference


if __name__ == "__main__":
    unittest.main()
