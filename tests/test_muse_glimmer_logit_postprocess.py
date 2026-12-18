# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_glimmer_logit_postprocess``."""

import inspect
import unittest

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import muse_glimmer_logit_postprocess as op
from torchtitan_kernels.kernels.inductor_triton.muse_glimmer_logit_postprocess import (
    REGION,
)

# Muse Glimmer 30B's lm_head config.
OUTPUT_MULTIPLIER = 0.19611613513
OUTPUT_SOFT_CAP_TEMP = 20.0

# (num_tokens, dims, output_soft_cap_temp): every model's dims at a few token
# counts.
CASES = [
    (t, dims, OUTPUT_SOFT_CAP_TEMP)
    for dims in op.MODEL_DIMS.values()
    for t in (256, 129, 2)
]
# torchtitan's uncapped path: no flavor uses it, so only native runs it.
UNCAPPED_CASES = [(129, {"V": 202048}, None)]


class TestMuseGlimmerLogitPostprocess(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_glimmer_logit_postprocess)
    NATIVE = staticmethod(op.native_muse_glimmer_logit_postprocess)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, OUTPUT_SOFT_CAP_TEMP)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, _ = case
        torch.manual_seed(seed)
        # bf16 logits; scaled so that the soft cap saturates for the largest.
        logits_TV = 64 * torch.randn(
            num_tokens, dims["V"], device="cuda", dtype=torch.bfloat16
        )
        tangent = torch.randn(num_tokens, dims["V"], device="cuda")  # fp32 output
        return [logits_TV.requires_grad_(True)], [tangent]

    def scalars(self, case):
        _, _, output_soft_cap_temp = case
        return {
            "output_multiplier": OUTPUT_MULTIPLIER,
            "output_soft_cap_temp": output_soft_cap_temp,
        }

    def unsupported_inputs(self, backend):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        return [
            [torch.randn(64, 128, device="cuda")],  # fp32 logits
            [torch.randn(128, 64, **kw).t()],  # vocab-major
            # Inductor compiles each symbolic size as >= 2.
            [torch.randn(1, 128, **kw)],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. From about 10k tokens every model's
        # [T, V] tensors reach 2^31 elements; the specialization indexes with
        # int64 and runs them.
        for dims in op.MODEL_DIMS.values():
            logits_TV = torch.empty(2**14, dims["V"], device="meta")
            with self.subTest(dims=dims):
                spec = REGION.specialization(
                    [logits_TV.bfloat16()], **self.scalars(CASES[0])
                )
                self.assertEqual(spec, "bf16")

    def test_native_matches_torchtitan_uncapped(self):
        if not HAS_TORCHTITAN:
            self.skipTest("torchtitan is not installed")
        reference = self.torchtitan_reference()
        for case in UNCAPPED_CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                self.assert_bitwise(
                    forward_backward(self.NATIVE, primals, tangents, **kw),
                    forward_backward(reference, primals, tangents, **kw),
                )

    def torchtitan_reference(self):
        from torchtitan.models.muse_glimmer.model import SoftCappedLinear

        postprocess = inspect.unwrap(SoftCappedLinear.postprocess_logits)

        def reference(logits_TV, *, output_multiplier, output_soft_cap_temp):
            # postprocess_logits reads only the config, not the weight.
            with torch.device("cuda"):
                lm_head = SoftCappedLinear.Config(
                    in_features=1,
                    out_features=1,
                    output_multiplier=output_multiplier,
                    output_soft_cap_temp=output_soft_cap_temp,
                ).build()
            return postprocess(lm_head, logits_TV)

        return reference


if __name__ == "__main__":
    unittest.main()
