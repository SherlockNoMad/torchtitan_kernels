# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mxfp8_linear_quantize_1x32``."""

import importlib.util
import inspect
import unittest
from unittest import mock

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import mxfp8_linear_quantize_1x32 as op

KERNEL = "torchtitan_kernels.interfaces.mxfp8_linear_quantize_1x32.mxfp8_linear_quantize_1x32"

# TorchAO's MXFP8 cast, the native reference, runs on compute capability 10.0+.
HAS_MXFP8_CAST = (
    importlib.util.find_spec("torchao") is not None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() >= (10, 0)
)

# (num_tokens, dims): every distinct cast at a few token counts. 33 and 1 pad
# to 32-row blocks, and leave the swizzled scales' 128-row tiles part empty.
_DIMS = {repr(d): d for d in op.MODEL_DIMS.values()}.values()
CASES = [(t, dims) for dims in _DIMS for t in (256, 33, 1)]


@unittest.skipUnless(HAS_MXFP8_CAST, "needs TorchAO and compute capability 10.0+")
class TestMxfp8LinearQuantize1x32(OpContract, unittest.TestCase):
    OP = staticmethod(op.mxfp8_linear_quantize_1x32)
    NATIVE = staticmethod(op.native_mxfp8_linear_quantize_1x32)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        k = dims["K"]
        torch.manual_seed(seed)
        # Activations or gradients, bf16. Each 1x32 block gets its own power
        # of two, so blocks' scales differ; a few blocks are tiny enough for
        # E8M0's smallest scale (e = 0), and a few are zero.
        x_MK = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16)
        exponents = torch.randint(-24, 9, (num_tokens, k // 32), device="cuda")
        draw = torch.rand(exponents.shape, device="cuda")
        exponents[draw < 0.01] = -122
        block_scales = torch.exp2(exponents.float())
        block_scales[draw > 0.99] = 0.0
        x_MK = (x_MK.float() * block_scales.repeat_interleave(32, dim=1)).bfloat16()
        # The cast runs with autograd off: no gradient.
        return [x_MK], [None] * 4

    def scalars(self, case):
        _, dims = case
        return {"rowwise": dims["rowwise"], "colwise": dims["colwise"]}

    def unsupported_inputs(self, backend):
        num_tokens, dims = CASES[0]
        x_MK = torch.randn(num_tokens, dims["K"], device="cuda", dtype=torch.bfloat16)
        return [
            [x_MK.float()],  # fp32
            [x_MK[:, :-16]],  # K not a multiple of 32
            [x_MK[:0]],  # no rows
            [x_MK.unsqueeze(0)],  # [B, M, K]
        ]

    def _assert_triton_bitwise(self, x_MK):
        for rowwise, colwise in ((True, False), (False, True), (True, True)):
            kw = {"rowwise": rowwise, "colwise": colwise}
            with self.subTest(**kw):
                got = self._op(x_MK, backend="triton", **kw)
                want = op.native_mxfp8_linear_quantize_1x32(x_MK, **kw)
                for g, w in zip(got, want, strict=True):
                    self.assertEqual(g.stride(), w.stride())
                self.assert_bitwise(got, want)

    def test_triton_bitwise_special_values(self):
        # NaN and Inf blocks (e = 255), the largest bf16, subnormals, -0.0,
        # values that land at and past 448, and a column-major x.
        torch.manual_seed(0)
        x_MK = torch.randn(96, 256, device="cuda", dtype=torch.bfloat16)
        x_MK[0, 3] = float("nan")
        x_MK[5, 40] = float("inf")
        x_MK[9, 70] = -float("inf")
        x_MK[12, 100:132] = torch.finfo(torch.bfloat16).max
        x_MK[40:72, 7] = torch.finfo(torch.bfloat16).tiny / 64
        x_MK[80, 160:192] = -0.0
        x_MK[33:37, 200] = torch.tensor([448.0, 449.0, 464.0, 479.0])
        self._assert_triton_bitwise(x_MK)
        self._assert_triton_bitwise(x_MK.t().contiguous().t())

    def test_triton_bitwise_every_amax(self):
        # One rowwise and one colwise block per finite bf16 magnitude: every
        # E8M0 scale RCEIL can round to, and the elements around it.
        magnitudes = torch.arange(0x7F80, device="cuda", dtype=torch.int32)
        amax = magnitudes.to(torch.int16).view(torch.bfloat16)
        x_MK = torch.empty(amax.numel(), 32, device="cuda", dtype=torch.bfloat16)
        x_MK[:] = torch.linspace(-1, 1, 32, device="cuda").bfloat16() * amax[:, None]
        x_MK[:, 0] = amax
        self._assert_triton_bitwise(x_MK)
        self._assert_triton_bitwise(x_MK.t().contiguous())

    def test_triton_needs_an_orientation(self):
        (x_MK,), _ = self.make_inputs(CASES[0])
        with self.assertRaises(ValueError):
            self._op(x_MK, rowwise=False, colwise=False, backend="triton")

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _quantize_mxfp8_1x32 runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.quantization.mxfp8.linear import _quantize_mxfp8_1x32

        # Both orientations, and rows padded to a 32-row block.
        case = (33, op.MODEL_DIMS["DeepSeek-V3 671B wkv_b input"])
        (x_MK,), _ = self.make_inputs(case)
        kw = self.scalars(case)
        triton = op._triton_mxfp8_linear_quantize_1x32
        with mock.patch.object(
            op, "_triton_mxfp8_linear_quantize_1x32", wraps=triton
        ) as spy:
            with override_kernels({"mxfp8_linear_quantize_1x32": KERNEL}):
                got = _quantize_mxfp8_1x32(x_MK, **kw)
        spy.assert_called_once()
        self.assert_bitwise(got, inspect.unwrap(_quantize_mxfp8_1x32)(x_MK, **kw))

    def torchtitan_reference(self):
        try:
            from torchtitan.quantization.mxfp8 import linear
        except ImportError:  # torchtitan without TorchAO's MXFP8 kernels
            return None

        # torchtitan before the override point (SherlockNoMad/torchtitan#20)
        # inlines the same calls in _MXFP8LinearFunction.
        reference = getattr(linear, "_quantize_mxfp8_1x32", None)
        return None if reference is None else inspect.unwrap(reference)


if __name__ == "__main__":
    unittest.main()
