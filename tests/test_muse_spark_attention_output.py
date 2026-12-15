# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_attention_output``."""

import inspect
import unittest

import torch

from contract import OpContract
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
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_heads, head_dim = dims["N"], dims["H"]
        if layout == "token_major":
            output_TNH = torch.randn(num_tokens, num_heads, head_dim, **kw)
        else:
            output_TNH = torch.randn(num_heads, num_tokens, head_dim, **kw).transpose(
                0, 1
            )
        output_gate_TO = None
        if gated:
            output_gate_TO = torch.randn(
                num_tokens, num_heads * head_dim, **kw
            ).requires_grad_(True)
        primals = [output_TNH.requires_grad_(True), output_gate_TO]
        return primals, [torch.randn(num_tokens, num_heads * head_dim, **kw)]

    def scalars(self, case):
        return {"norm_eps": NORM_EPS}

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
