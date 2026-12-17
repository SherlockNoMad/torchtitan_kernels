# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.swiglu``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import swiglu as op
from torchtitan_kernels.kernels.inductor_triton.swiglu import recipe, REGION

# (num_tokens, dims): every model's dims at a few token counts, then shapes no
# model uses.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)] + [
    (7, {"F": 3}),
    (2, {"F": 2}),
]


class TestSwiglu(OpContract, unittest.TestCase):
    OP = staticmethod(op.swiglu)
    NATIVE = staticmethod(op.native_swiglu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def make_inputs(self, case, seed=0, dtype=torch.bfloat16):
        num_tokens, dims = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens, hidden_dim=dims["F"], dtype=dtype
        )
        tangent = torch.randn(num_tokens, dims["F"], device="cuda")
        return primals, [tangent.to(dtype)]

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import BinaryActivationFn, SwiGLU

        activation = SwiGLU.Config().build()
        call = inspect.unwrap(BinaryActivationFn.__call__)
        return lambda gate_up_T2F: call(activation, gate_up_T2F)

    def unsupported_inputs(self, backend):
        gate_up_2TF = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)
        return [
            self.make_inputs((64, {"F": 128}), dtype=torch.float16)[0],
            [gate_up_2TF.transpose(0, 1)],  # gate and up not interleaved by token
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, {"F": 128}))[0],
            self.make_inputs((64, {"F": 1}))[0],
        ]

    def test_offsets_ignored(self):
        # Routed experts pass offsets; every backend computes every row.
        primals, tangents = self.make_inputs((256, {"F": 512}))
        offsets = torch.tensor([100, 200], device="cuda", dtype=torch.int32)
        for backend in ("native", "inductor_triton"):
            with self.subTest(backend=backend):
                self.assert_bitwise(
                    forward_backward(
                        op.swiglu, primals, tangents, offsets=offsets, backend=backend
                    ),
                    forward_backward(op.native_swiglu, primals, tangents),
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. 2**31 elements overflow the int32
        # specialization's indexing, a guard it checks, so the int64 one runs,
        # up to 1M tokens of the largest hidden dim.
        kw = dict(device="meta", dtype=torch.bfloat16)
        num_tokens = 2**31 // (2 * 8192)
        for shape, name in [
            ((num_tokens - 1, 2, 8192), "bf16"),
            ((num_tokens, 2, 8192), "bf16_int64_indexing"),
            (
                (2**20, 2, max(d["F"] for d in op.MODEL_DIMS.values())),
                "bf16_int64_indexing",
            ),
        ]:
            self.assertEqual(REGION.specialization([torch.empty(shape, **kw)]), name)


if __name__ == "__main__":
    unittest.main()
