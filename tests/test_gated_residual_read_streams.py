# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gated_residual_read_streams``."""

import inspect
import unittest
from unittest import mock

import torch
from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import gated_residual_read_streams as op
from torchtitan_kernels.kernels.inductor_triton.gated_residual_read_streams import (
    recipe,
    REGION,
)
from torchtitan_kernels.kernels.triton.gated_residual_read_streams import (
    kernels as triton_kernels,
)

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestGatedResidualReadStreams(OpContract, unittest.TestCase):
    OP = staticmethod(op.gated_residual_read_streams)
    NATIVE = staticmethod(op.native_gated_residual_read_streams)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        assert dims["S"] == recipe.NUM_STREAMS
        primals = recipe.make_primals(num_tokens=num_tokens, dim=dims["D"])
        tangent_TD = torch.randn(
            num_tokens, dims["D"], device="cuda", dtype=torch.bfloat16
        )
        return primals, [tangent_TD]

    def unsupported_inputs(self, backend):
        if backend == "triton":
            return []  # the triton backend runs native on inputs its kernels don't take
        read_logits_TC, x_norm_TC, _ = self.make_inputs(CASES[0])[0]
        return [
            [read_logits_TC.float(), x_norm_TC.float(), 4],
            [read_logits_TC.t().contiguous().t(), x_norm_TC, 4],
            [read_logits_TC, x_norm_TC, 2],  # another num_streams
            self.make_inputs((129, {"S": 4, "D": 64}))[0],  # a D no model uses
        ]

    def test_triton_falls_back_to_native(self):
        # The model shapes, one token included, and other D that are multiples
        # of 512 run the kernels; inputs they don't take run native, through
        # the triton backend too.
        native = op.native_gated_residual_read_streams
        (read_logits_TC, x_norm_TC, _), (grad_TD,) = self.make_inputs(CASES[0])
        (one_logits_TC, one_x_TC, _), (one_grad_TD,) = self.make_inputs(
            (1, CASES[0][1])
        )
        (d512_logits_TC, d512_x_TC, _), (d512_grad_TD,) = self.make_inputs(
            (129, {"S": 4, "D": 512})
        )
        (d64_logits_TC, d64_x_TC, _), (d64_grad_TD,) = self.make_inputs(
            (129, {"S": 4, "D": 64})
        )
        for name, primals, grad, uses_native in [
            ("model case", [read_logits_TC, x_norm_TC, 4], grad_TD, False),
            ("one token", [one_logits_TC, one_x_TC, 4], one_grad_TD, False),
            ("D = 512", [d512_logits_TC, d512_x_TC, 4], d512_grad_TD, False),
            (
                "fp32",
                [read_logits_TC.float(), x_norm_TC.float(), 4],
                grad_TD.float(),
                True,
            ),
            (
                "logits [C, T] in memory",
                [read_logits_TC.t().contiguous().t(), x_norm_TC, 4],
                grad_TD,
                True,
            ),
            ("2 streams", [read_logits_TC, x_norm_TC, 2], None, True),
            ("D = 64", [d64_logits_TC, d64_x_TC, 4], d64_grad_TD, True),
        ]:
            if grad is None:
                grad = torch.randn(
                    primals[0].shape[0],
                    primals[0].shape[1] // primals[2],
                    device="cuda",
                    dtype=primals[0].dtype,
                )
            with (
                self.subTest(name),
                mock.patch.object(
                    op, "native_gated_residual_read_streams", wraps=native
                ) as spy,
            ):
                got = forward_backward(self._op, primals, [grad], backend="triton")
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(got, forward_backward(native, primals, [grad]))

    def test_every_bf16_value(self):
        # Every bf16 read logit (NaNs, infinities, subnormals, both zeros) in
        # every stream, then every bf16 stream value and output gradient, then
        # -0 products in all four streams (x = -0, or sigmoid 0 times x < 0),
        # whose mean native's reduction makes +0, then subnormal logit
        # gradients, which round as ATen's sigmoid backward orders its
        # products: bitwise with native, on each backend that claims it.
        native = op.native_gated_residual_read_streams
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        kw = dict(device="cuda", dtype=torch.bfloat16)
        for model, dims in op.MODEL_DIMS.items():
            dim = dims["D"]
            num_tokens = -(-(2**16) // dim)
            token = torch.arange(num_tokens, device="cuda")[:, None, None]
            stream = torch.arange(4, device="cuda")[None, :, None]
            col = torch.arange(dim, device="cuda")[None, None, :]
            # stream s of token t, column c: bf16 pattern t * D + c + 4099 s
            every = (token * dim + col + 4099 * stream) % 2**16 - 2**15
            every_TC = (
                every.to(torch.int16).view(torch.bfloat16).reshape(num_tokens, -1)
            )
            every_TD = every[:, 0].to(torch.int16).view(torch.bfloat16)
            torch.manual_seed(0)
            random_TC = torch.randn(num_tokens, 4 * dim, **kw)
            random_TD = torch.randn(num_tokens, dim, **kw)
            even = torch.arange(num_tokens, device="cuda")[:, None] % 2 == 0
            zero_logits_TC = torch.where(even, random_TC, -torch.inf).to(**kw)
            zero_x_TC = torch.where(even, -0.0, -random_TC.abs() - 1).to(**kw)
            # sigmoid'(l) ~ 1e-7 times grad_sig ~ 1e-32: subnormal, where
            # Inductor's order, a * (b * (1 - b)), differs in 2e-4 of them
            tiny_logits_TC = (random_TC.float() - 15).clamp(-17, -13).to(**kw)
            tiny_x_TC = (random_TC.flip(1).float() * 1e-9).to(**kw)
            tiny_TD = (random_TD.float() * 4e-23).to(**kw)
            for name, logits, x, grad in [
                ("every logit", every_TC, random_TC, random_TD),
                ("every x and gradient", random_TC, every_TC, every_TD),
                ("-0 products", zero_logits_TC, zero_x_TC, random_TD),
                ("subnormal logit gradients", tiny_logits_TC, tiny_x_TC, tiny_TD),
            ]:
                primals = [logits.requires_grad_(), x.requires_grad_(), 4]
                want = forward_backward(native, primals, [grad])
                self.assertTrue(triton_kernels.covers(*primals))
                for backend in backends:
                    with self.subTest(model=model, case=name, backend=backend):
                        self.assert_bitwise(
                            forward_backward(
                                self._op, primals, [grad], backend=backend
                            ),
                            want,
                        )

    def test_int64_indexing(self):
        # Shapes only: meta tensors up to 1M tokens. The specializations index
        # with int64, so the per-D one runs inputs of 2^31 elements or more.
        for num_tokens, dim, name in [
            (2**20, 2560, "bf16_2560"),
            (2**20, 2048, "bf16_2048"),
            (2**18, 2048, "bf16_2048"),
            (2**18 - 1, 2048, "bf16_2048"),
        ]:
            x_TC = torch.empty(num_tokens, 4 * dim, device="meta", dtype=torch.bfloat16)
            with self.subTest(num_tokens=num_tokens, dim=dim):
                self.assertEqual(REGION.specialization([x_TC, x_TC, 4]), name)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.model import GatedResidual

        return inspect.unwrap(GatedResidual.read_streams)


if __name__ == "__main__":
    unittest.main()
