# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.residual_sum_and_rmsnorm``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import residual_sum_and_rmsnorm as op

# (num_tokens, model): every model's dims at a few token counts.
CASES = [(t, model) for model in op.MODEL_DIMS for t in (256, 129, 2)]

# The ffn_norm eps of each model's flavors.
_EPS = {
    "Llama 3": 1e-5,
    "Qwen3": 1e-6,
    "DeepSeek-V3": 1e-6,
    "Kimi K2.7": 1e-5,
    "gpt-oss": 1e-5,
}


class TestResidualSumAndRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.residual_sum_and_rmsnorm)
    NATIVE = staticmethod(op.native_residual_sum_and_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model)

    def make_inputs(self, case, seed=0):
        num_tokens, model = case
        dim = op.MODEL_DIMS[model]["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        residual_TD = torch.randn(num_tokens, dim, **kw).requires_grad_(True)
        delta_TD = torch.randn(num_tokens, dim, **kw).requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_D = (1.0 + 0.1 * torch.randn(dim, **kw)).requires_grad_(True)
        tangents = [torch.randn(num_tokens, dim, **kw) for _ in range(2)]
        return [residual_TD, delta_TD, weight_D], tangents

    def scalars(self, case):
        return {"eps": _EPS[case[1].rsplit(" ", 1)[0]]}

    def unsupported_inputs(self, backend):
        (residual_TD, delta_TD, weight_D), _ = self.make_inputs(CASES[0])
        return [
            [residual_TD.float(), delta_TD.float(), weight_D.float()],
            # An fp32 weight with bf16 activations: native's fused RMSNorm
            # takes only a weight of the input's dtype.
            [residual_TD, delta_TD, weight_D.float()],
            [residual_TD.t().contiguous().t(), delta_TD, weight_D],
            [residual_TD, delta_TD, weight_D.repeat(2)[::2]],
            # D not a multiple of 8, and past the widest model.
            [t[..., :2044].contiguous() for t in (residual_TD, delta_TD, weight_D)],
            [t.repeat(1, 9)[:, :16392].contiguous() for t in (residual_TD, delta_TD)]
            + [weight_D.repeat(9)[:16392].contiguous()],
            [residual_TD[None], delta_TD[None], weight_D],
            [residual_TD[:0], delta_TD[:0], weight_D],
        ]

    def _assert_triton_bitwise(self, primals, tangents, eps):
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", eps=eps),
            forward_backward(
                op.native_residual_sum_and_rmsnorm, primals, tangents, eps=eps
            ),
        )

    def test_triton_extreme_rows(self):
        # Rows whose sum of squares overflows (rstd 0), underflows below eps,
        # or is 0, next to normal rows, at a width whose input gradient folds
        # xh * mean into the subtraction (2048) and one where it doesn't
        # (8192).
        for model in ("Qwen3 1.7B", "Llama 3 70B"):
            with self.subTest(model=model):
                primals, tangents = self.make_inputs((256, model))
                with torch.no_grad():
                    for p in primals[:2]:
                        p[:64].mul_(1e30)
                        p[64:128].mul_(1e-30)
                        p[128:136].zero_()
                self._assert_triton_bitwise(primals, tangents, 1e-6)

    def _width_inputs(self, dim, num_tokens, spread):
        # Inputs at a width no model uses. With spread, rows over 80 octaves,
        # the weight over 12 and the output gradient's rows over 40: a sum in
        # another order rounds differently there, where normal values often
        # hide it under the bf16 rounding.
        g = torch.Generator(device="cuda").manual_seed(dim * 7 + num_tokens)

        def randn(*shape):
            return torch.randn(*shape, device="cuda", generator=g)

        def octaves(*shape, n):
            return torch.exp2(
                torch.randint(-n, n, shape, device="cuda", generator=g).float()
            )

        residual, delta, grad_h, grad_out = (randn(num_tokens, dim) for _ in range(4))
        weight = 1.0 + 0.1 * randn(dim)
        if spread:
            scale = octaves(num_tokens, 1, n=40)
            residual, delta = residual * scale, delta * scale
            weight = weight * octaves(dim, n=6)
            grad_out = grad_out * octaves(num_tokens, 1, n=20)
        primals = [
            t.to(torch.bfloat16).requires_grad_(True) for t in (residual, delta, weight)
        ]
        return primals, [grad_h.to(torch.bfloat16), grad_out.to(torch.bfloat16)]

    def test_triton_four_vectors_per_lane(self):
        # Widths in (3072, 4096): 4 vectors per lane, a partial one counted
        # whole, where the fused kernel folds dy * w into the input
        # gradient's subtraction, as at 4096 (it differed in a few elements
        # when xh * mean was folded there).
        for dim in (3080, 3584, 4088):
            for spread in (False, True):
                with self.subTest(dim=dim, spread=spread):
                    primals, tangents = self._width_inputs(dim, 4096, spread)
                    self._assert_triton_bitwise(primals, tangents, 1e-5)

    def test_triton_narrow_rows(self):
        # Rows up to 512 wide: the forward on one warp (8 or 16 lanes per
        # row at D <= 128, where it had no warp to launch on), and the
        # backward's weight gradient in the fused kernel's tiles of 128 /
        # lanes rows, each row slot its own sum, the slots added in order.
        for dim in (64, 128, 200, 512):
            for num_tokens in (7, 129, 4096):
                with self.subTest(dim=dim, num_tokens=num_tokens):
                    primals, tangents = self._width_inputs(dim, num_tokens, True)
                    self._assert_triton_bitwise(primals, tangents, 1e-5)

    def test_triton_misaligned_grad_out(self):
        # An output gradient at a 2-, 4- or 8-byte offset: native's RMSNorm
        # backward runs ATen's own kernel there (below 2^24 elements), in
        # another order, and the op runs native's backward. At a 16-byte
        # offset both run their fused kernels, as on a fresh gradient.
        for dim in (512, 2048, 3072, 4096, 8192):
            for num_tokens in (129, 4096):
                for offset in (1, 2, 4, 8):
                    with self.subTest(dim=dim, num_tokens=num_tokens, offset=offset):
                        primals, (grad_h, grad_out) = self._width_inputs(
                            dim, num_tokens, True
                        )
                        storage = grad_out.new_empty(grad_out.numel() + offset)
                        shifted = storage[offset:].view_as(grad_out).copy_(grad_out)
                        self._assert_triton_bitwise(primals, [grad_h, shifted], 1e-5)

    def test_triton_misaligned_grad_out_frozen_weight(self):
        # A frozen weight and an output gradient at a 2- or 8-byte offset:
        # native's backward runs ATen's own kernel below 2^24 elements and,
        # from 2^24, its fused kernel without the weight partials on an
        # aligned copy (folding xh * mean at D = 3584); the op runs native's
        # backward with native's output mask.
        for dim, num_tokens in ((3584, 129), (3584, 4682), (4096, 129), (4096, 4096)):
            for offset in (1, 4):
                with self.subTest(dim=dim, num_tokens=num_tokens, offset=offset):
                    primals, (grad_h, grad_out) = self._width_inputs(
                        dim, num_tokens, True
                    )
                    primals[2] = primals[2].detach()
                    storage = grad_out.new_empty(grad_out.numel() + offset)
                    shifted = storage[offset:].view_as(grad_out).copy_(grad_out)
                    self._assert_triton_bitwise(primals, [grad_h, shifted], 1e-5)

    def test_triton_frozen_weight(self):
        # Without the weight's gradient native's fused backward compiles
        # without the weight-gradient partials; the input gradient keeps its
        # bits.
        for model in ("Qwen3 1.7B", "Llama 3 70B"):
            with self.subTest(model=model):
                primals, tangents = self.make_inputs((4096, model))
                primals[2] = primals[2].detach()
                self._assert_triton_bitwise(primals, tangents, 1e-5)

    def test_triton_frozen_weight_widths(self):
        # A frozen weight at D in (3072, 4096): there the fused backward
        # compiled without the weight-gradient partials folds xh * mean into
        # the input gradient's subtraction (it reloads dy, and folds dy * w,
        # only from 4096), where with the partials it folds dy * w. Plus
        # widths on either side.
        for dim in (2048, 3072, 3080, 3584, 4088, 4096, 8192):
            for spread in (False, True):
                with self.subTest(dim=dim, spread=spread):
                    primals, tangents = self._width_inputs(dim, 4096, spread)
                    primals[2] = primals[2].detach()
                    self._assert_triton_bitwise(primals, tangents, 1e-5)

    def torchtitan_reference(self):
        from torchtitan.models.common.nn_modules import RMSNorm
        from torchtitan.models.common.norm import residual_sum_and_norm

        reference_fn = inspect.unwrap(residual_sum_and_norm)

        def reference(residual_TD, delta_TD, weight_D, *, eps):
            holder = torch.nn.Module()
            with torch.device("cuda"):
                holder.norm = RMSNorm.Config(
                    normalized_shape=residual_TD.shape[-1], eps=eps
                ).build()
            # functional_call runs the region with the test's weight in the norm.
            holder.forward = lambda residual, delta: reference_fn(
                residual, delta, holder.norm
            )
            return torch.func.functional_call(
                holder, {"norm.weight": weight_D}, (residual_TD, delta_TD)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
