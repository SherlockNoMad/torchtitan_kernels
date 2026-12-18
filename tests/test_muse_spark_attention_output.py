# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_attention_output``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import muse_spark_attention_output as op
from torchtitan_kernels.kernels.inductor_triton.muse_spark_attention_output import (
    recipe,
    REGION,
)

NORM_EPS = 1e-5

# (num_tokens, dims, layout, gated): every model's dims at a few token counts,
# then an ungated call. Flex attention returns token-major outputs; the region
# also takes head-major ones.
CASES = [
    (t, dims, layout, True)
    for dims in op.MODEL_DIMS.values()
    for t, layout in ((256, "token_major"), (129, "head_major"), (2, "token_major"))
] + [(256, op.MODEL_DIMS["Muse Spark 816B-A42B"], "token_major", False)]


class TestMuseSparkAttentionOutput(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_spark_attention_output)
    NATIVE = staticmethod(op.native_muse_spark_attention_output)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel needs it to stay close to native; default torch.compile doesn't compute as native does.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, "token_major", True)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, layout, gated = case
        torch.manual_seed(seed)
        num_heads, head_dim = dims["N"], dims["H"]
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            num_heads=num_heads,
            head_dim=head_dim,
            layout=layout,
            gated=gated,
        )
        tangent_TO = torch.randn(
            num_tokens, num_heads * head_dim, device="cuda", dtype=torch.bfloat16
        )
        return primals, [tangent_TO]

    def scalars(self, case):
        return {"norm_eps": NORM_EPS}

    def unsupported_inputs(self, backend):
        output_TNH, output_gate_TO = self.make_inputs(CASES[0])[0]
        unsupported = [
            [output_TNH.float(), output_gate_TO.float()],
            [output_TNH.transpose(1, 2), output_gate_TO],
            [output_TNH[..., :32], output_gate_TO[:, ::2]],  # another head dim
        ]
        if backend == "triton":  # runs native on inputs its kernels don't take
            return []
        return unsupported

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too.
        (output_TNH, output_gate_TO), (tangent_TO,) = self.make_inputs(CASES[0])
        # A contiguous output_TNH 8 bytes past alignment.
        num_tokens, num_heads, head_dim = output_TNH.shape
        numel = (num_tokens - 1) * num_heads * head_dim
        unaligned_TNH = output_TNH.flatten()[4 : 4 + numel]
        native = op.native_muse_spark_attention_output
        kw = self.scalars(CASES[0])
        for name, primals, tangents, uses_native in [
            ("model case", [output_TNH, output_gate_TO], [tangent_TO], False),
            (
                "fp32",
                [output_TNH.float(), output_gate_TO.float()],
                [tangent_TO.float()],
                True,
            ),
            (
                "strided head dim",
                [output_TNH.transpose(1, 2), output_gate_TO],
                [tangent_TO],
                True,
            ),
            (
                "strided gate",
                [output_TNH[..., : head_dim // 2], output_gate_TO[:, ::2]],
                [tangent_TO[:, ::2]],
                True,
            ),
            (
                "8-byte offset",
                [unaligned_TNH.view(-1, num_heads, head_dim), output_gate_TO[1:]],
                [tangent_TO[1:]],
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_muse_spark_attention_output", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors at 1M tokens. 2^31 elements or more
        # overflow the int32 specializations' indexing, a guard they check, so
        # the int64 ones run.
        kw = dict(device="meta", dtype=torch.bfloat16)
        output_gate_TO = torch.empty(2**20, 128 * 64, **kw)
        for output_TNH, name in [
            (torch.empty(2**20, 128, 64, **kw), "bf16_token_major_int64_indexing"),
            (
                torch.empty(128, 2**20, 64, **kw).transpose(0, 1),
                "bf16_head_major_int64_indexing",
            ),
        ]:
            with self.subTest(name=name):
                self.assertEqual(
                    REGION.specialization(
                        [output_TNH, output_gate_TO], norm_eps=NORM_EPS
                    ),
                    name,
                )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: each head's mean square adds in Inductor's order, so
        # outputs and gradients can differ by a bf16 rounding step.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                torch.testing.assert_close(
                    forward_backward(
                        op.muse_spark_attention_output,
                        primals,
                        tangents,
                        backend="inductor_triton",
                        **kw,
                    ),
                    forward_backward(
                        op.native_muse_spark_attention_output, primals, tangents, **kw
                    ),
                )

    def test_triton_every_bf16_gate(self):
        # The triton kernels compute the sigmoid with Triton's fast exp and
        # division, which give ATen's bf16 sigmoid for every bf16 input on the
        # target; the gate here takes every bf16 value but NaN.
        bits_G = torch.arange(-(2**15), 2**15, device="cuda", dtype=torch.int32)
        gate_G = bits_G.to(torch.int16).view(torch.bfloat16)
        gate_G = gate_G[~gate_G.isnan()]
        num_tokens = -(-gate_G.numel() // (16 * 64))
        gate_TO = gate_G.repeat(2)[: num_tokens * 16 * 64].view(num_tokens, -1)
        dims = op.MODEL_DIMS["Muse Spark 816B-A42B (TP8)"]
        (output_TNH, _), tangents = self.make_inputs(
            (num_tokens, dims, "token_major", False)
        )
        primals = [output_TNH, gate_TO.clone().requires_grad_(True)]
        kw = self.scalars(None)
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(self.NATIVE, primals, tangents, **kw),
        )

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.muse_spark.flavors import build_model_config
        from torchtitan.models.muse_spark.model import MuseSparkAttention

        config = (
            build_model_config("816B-A42B", parallelism=ParallelismConfig())
            .layers[0]
            .attention
        )
        # The method reads no weights (the output norm has none): keep them on meta.
        with torch.device("meta"):
            attention = config.build()
        method = inspect.unwrap(MuseSparkAttention._flatten_attention_output)

        def reference(output_TNH, output_gate_TO, *, norm_eps):
            self.assertEqual(attention.output_norm.eps, norm_eps)
            return method(attention, output_TNH, output_gate_TO)

        return reference


if __name__ == "__main__":
    unittest.main()
