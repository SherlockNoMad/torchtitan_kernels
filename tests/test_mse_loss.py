# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mse_loss``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import mse_loss as op
from torchtitan_kernels.kernels.inductor_triton.mse_loss import REGION

# Distinct dims (the Flux flavors share theirs).
DIMS = list({tuple(d.items()): d for d in op.MODEL_DIMS.values()}.values())

# The Flux Dev and Schnell recipes use 32 and 64 images per microbatch,
# respectively. Each 256-pixel image contributes 256 latent patches.
CASES = [
    (b, p, dims) for dims in DIMS for b, p in ((32, 256), (64, 256), (3, 129), (1, 2))
]


class TestMseLoss(OpContract, unittest.TestCase):
    OP = staticmethod(op.mse_loss)
    NATIVE = staticmethod(op.native_mse_loss)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # 256 patches per 256-pixel image.
        return (max(1, num_tokens // 256), 256, dims)

    def make_inputs(self, case, seed=0):
        num_images, num_patches, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        shape = (num_images, num_patches, dims["C"])
        pred_BLC = torch.randn(shape, **kw).requires_grad_(True)
        # The velocity target noise - latents takes no gradient.
        labels_BLC = torch.randn(shape, **kw) - torch.randn(shape, **kw)
        # The summed loss is divided by the step's token count.
        grad_loss = torch.rand((), device="cuda") / (num_images * num_patches)
        return [pred_BLC, labels_BLC], [grad_loss]

    def unsupported_inputs(self, backend):
        pred_BLC, labels_BLC = self.make_inputs(CASES[0])[0]
        unsupported = [
            [pred_BLC.float(), labels_BLC.float()],
            [pred_BLC.transpose(1, 2), labels_BLC.transpose(1, 2)],
        ]
        if backend == "triton":
            # Fewer than 2048 elements, where ATen sums with a smaller block,
            # and an element count not a multiple of 4.
            return unsupported + [
                self.make_inputs((1, 31, {"C": 64}))[0],
                self.make_inputs((3, 129, {"C": 63}))[0],
            ]
        # Inductor compiles each symbolic size as >= 2.
        return unsupported + [[pred_BLC[:1], labels_BLC[:1]]]

    def test_triton_edge_inputs(self):
        # The fewest elements the kernels take (2048), and the fewest with more
        # than 1024 CTAs (1025): the last CTA's threads each add three CTAs'
        # sums.
        for case in [(1, 32, {"C": 64}), (1, 2**21 + 32, {"C": 64})]:
            primals, tangents = self.make_inputs(case)
            with self.subTest(case=case):
                self.assert_bitwise(
                    forward_backward(self._op, primals, tangents, backend="triton"),
                    forward_backward(op.native_mse_loss, primals, tangents),
                )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's sum adds in its own order. The loss agrees
        # to fp32 rounding; the elementwise gradient is bitwise.
        for case in self.CASES:
            if case[0] < 2:  # one image: see unsupported_inputs
                continue
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got_loss, got_grad = forward_backward(
                    self._op, primals, tangents, backend="inductor_triton"
                )
                want_loss, want_grad = forward_backward(self.NATIVE, primals, tangents)
                torch.testing.assert_close(got_loss, want_loss, rtol=1e-6, atol=0)
                self.assert_bitwise([got_grad], [want_grad])

    def torchtitan_reference(self):
        from torchtitan.components.loss import mse_loss

        return inspect.unwrap(mse_loss)


if __name__ == "__main__":
    unittest.main()
