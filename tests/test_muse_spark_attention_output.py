# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_attention_output``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import muse_spark_attention_output as op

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
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, "token_major", True)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, layout, gated = case
        torch.manual_seed(seed)
        num_heads, head_dim = dims["N"], dims["H"]
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # token_major: a contiguous [T, N, H]; head_major: a [N, T, H]
        # attention output, transposed.
        if layout == "token_major":
            output_TNH = torch.randn(num_tokens, num_heads, head_dim, **kw)
        else:
            output_TNH = torch.randn(num_heads, num_tokens, head_dim, **kw)
            output_TNH = output_TNH.transpose(0, 1)
        output_gate_TO = None
        if gated:
            output_gate_TO = torch.randn(
                num_tokens, num_heads * head_dim, **kw
            ).requires_grad_(True)
        # detach: the transposed view becomes a leaf.
        primals = [output_TNH.detach().requires_grad_(True), output_gate_TO]
        tangent_TO = torch.randn(
            num_tokens, num_heads * head_dim, device="cuda", dtype=torch.bfloat16
        )
        return primals, [tangent_TO]

    def scalars(self, case):
        return {"norm_eps": NORM_EPS}

    def unsupported_inputs(self, backend):
        output_TNH, output_gate_TO = self.make_inputs(CASES[0])[0]
        # fp32, a strided head dim, another head dim with a strided gate, and
        # a contiguous output_TNH 8 bytes past alignment.
        num_tokens, num_heads, head_dim = output_TNH.shape
        numel = (num_tokens - 1) * num_heads * head_dim
        unaligned_TNH = output_TNH.flatten()[4 : 4 + numel]
        unaligned_TNH = unaligned_TNH.view(-1, num_heads, head_dim)
        return [
            [output_TNH.float(), output_gate_TO.float()],
            [output_TNH.transpose(1, 2), output_gate_TO],
            [output_TNH[..., :32], output_gate_TO[:, ::2]],
            [unaligned_TNH, output_gate_TO[1:]],
        ]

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
