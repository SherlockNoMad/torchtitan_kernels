# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_l2_clip``."""

import contextlib
import functools
import inspect
import math
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import inkling2_l2_clip as op
from torchtitan_kernels.kernels.triton.column_sum_order import row_pieces
from torchtitan_kernels.kernels.triton.inkling2_l2_clip import kernels

KERNEL = "torchtitan_kernels.interfaces.inkling2_l2_clip.inkling2_l2_clip"

# Call site -> (threshold, scaled): Inkling2Attention's clip thresholds.
SITES = {
    "queries": (math.sqrt(512), True),
    "relative states": (8.0, True),
    "keys": (math.sqrt(512), False),
}
BF16, FP32 = torch.bfloat16, torch.float32


def _site(model):
    return next(site for site in SITES if model.endswith(site))


def _scale_positional(fn):
    """``fn(x, scale, *, threshold, ...)``: the contract differentiates the
    positional tensors, and the override takes ``scale`` by keyword."""

    @functools.wraps(fn)
    def call(x, scale, *, threshold, **kwargs):
        return fn(x, threshold, scale=scale, **kwargs)

    return call


# (num_tokens, call site, x dtype, scale dtype, heads, width): every call
# site's dims at a few token counts; bf16 scales (FSDP's mixed precision),
# fp32 ones (autocast), and fp32 x (fp32 compute).
CASES = list(
    dict.fromkeys(
        (t, _site(model), BF16, BF16, dims["H"], dims["W"])
        for model, dims in op.MODEL_DIMS.items()
        for t in (256, 129)
    )
) + [
    (256, "queries", BF16, FP32, 48, 128),
    (129, "relative states", BF16, FP32, 24, 16),
    (64, "queries", FP32, FP32, 24, 128),
    (64, "keys", FP32, FP32, 8, 128),
    (2, "relative states", BF16, BF16, 48, 16),
    (2, "keys", BF16, BF16, 8, 128),
]


class TestInkling2L2Clip(OpContract, unittest.TestCase):
    OP = staticmethod(_scale_positional(op.inkling2_l2_clip))
    NATIVE = staticmethod(_scale_positional(op.native_inkling2_l2_clip))
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # scale

    def scalars(self, case):
        return {"threshold": SITES[case[1]][0]}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, _site(model), BF16, BF16, dims["H"], dims["W"])

    def make_inputs(self, case, seed=0):
        num_tokens, site, dtype, scale_dtype, num_heads, width = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.float32)
        # Row norms on both sides of the threshold: some rows are clipped.
        spread_TH1 = 4 * torch.rand(num_tokens, num_heads, 1, **kw)
        x = spread_TH1 * torch.randn(num_tokens, num_heads, width, **kw)
        x[-1, 0] = 0  # a zero row: its norm's gradient is masked
        scale = None
        if SITES[site][1]:
            scale = (1 + 0.3 * torch.randn(num_heads, width, **kw)).to(scale_dtype)
            scale.requires_grad_(True)
        tangent = torch.randn(num_tokens, num_heads, width, **kw).to(dtype)
        return [x.to(dtype).requires_grad_(True), scale], [tangent]

    def unsupported_inputs(self, backend):
        (x, scale), _ = self.make_inputs((64, "queries", BF16, BF16, 4, 128))
        (x64, scale64), _ = self.make_inputs((64, "queries", BF16, BF16, 4, 64))
        # fp32 x without a scale, off 16-byte alignment: native reads it as is
        misaligned = torch.empty(x.numel() + 1, device="cuda")[1:].view(x.shape)
        return [
            [x.half(), scale],
            [x, scale.half()],
            [x64, scale64],  # W = 64
            [x.transpose(0, 1).contiguous().transpose(0, 1), scale],
            [x, scale.t().contiguous().t()],
            [x, scale[:2]],
            [misaligned.copy_(x), None],
        ]

    def test_bf16_scale_reaches_autograd_through_native_cast(self):
        # In the model a bf16 scale (FSDP's unsharded parameter) can serve
        # several calls (Inkling 2 Mini's recurrent layers). How their
        # gradients add up and reach FSDP's reduce-scatter depends on the
        # node that hands the parameter its gradient: native's is the cast
        # of scale.float(), so the triton backend's must be one too.
        def producer(out, leaf):
            stack, seen = [out.grad_fn], set()
            while stack:
                node = stack.pop()
                if node is None or node in seen:
                    continue
                seen.add(node)
                for nxt, _ in node.next_functions:
                    if getattr(nxt, "variable", None) is leaf:
                        return type(node).__name__
                    stack.append(nxt)
            return None

        case = (256, "queries", BF16, BF16, 48, 128)
        (x, scale), _ = self.make_inputs(case)
        kw = self.scalars(case)
        names = [
            producer(fn(x, kw["threshold"], scale=scale), scale)
            for fn in (
                op.native_inkling2_l2_clip,
                functools.partial(op.inkling2_l2_clip, backend="triton"),
            )
        ]
        self.assertEqual(names, ["ToCopyBackward0", "ToCopyBackward0"])

    def test_triton_forward_without_autograd(self):
        # A call autograd won't record (an RL generator's inference forward)
        # skips the fp32 cast of a bf16 scale and launches the forward alone,
        # with the same bits; on few rows and many (both launch shapes).
        from torchtitan_kernels.kernels.triton import inkling2_l2_clip as pkg

        many = [
            (4096, "queries", BF16, BF16, 48, 128),
            (4096, "relative states", BF16, BF16, 48, 16),
        ]
        modes = {
            "inference_mode": torch.inference_mode,
            "no_grad": torch.no_grad,
            "detached": contextlib.nullcontext,
        }
        for case in CASES + many:
            (x, scale), _ = self.make_inputs(case)
            x = x.detach()
            scale = None if scale is None else scale.detach()
            thr = self.scalars(case)["threshold"]
            want = op.native_inkling2_l2_clip(x, thr, scale=scale)
            for name, mode in modes.items():
                with self.subTest(case=case, mode=name), mode():
                    with mock.patch.object(
                        pkg, "_SCALED_CAST", wraps=pkg._SCALED_CAST
                    ) as cast_op:
                        got = op.inkling2_l2_clip(x, thr, scale=scale, backend="triton")
                    cast_op.assert_not_called()
                    self.assert_bitwise([got], [want])

    def test_triton_row_pieces(self):
        # From 87382 tokens at H = 48, W = 128, ATen's sum of scale's
        # gradient over the fp32 [T, 6144] products splits into row pieces
        # whose byte offsets fit in 32 bits, adds their sums in fp32 in
        # order, then rounds to bf16.
        case = (87400, "queries", BF16, BF16, 48, 128)
        self.assertEqual(len(row_pieces(87400, 48 * 128, element_size=4)), 2)
        primals, tangents = self.make_inputs(case)
        kw = self.scalars(case)
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(self.NATIVE, primals, tangents, **kw),
        )

    def test_triton_edge_values(self):
        # fp32 keys (x is y): rows whose clip factor rounds to exactly 1
        # (native's backward masks on r < 1), rows whose squares all
        # underflow (norm 0), small and denormal quotients y / norm (which
        # div.rn's fast path doesn't round right or flushes), signed zeros,
        # and -0 gradients (ATen's row sums start at +0).
        width, heads, thr = 128, 8, SITES["keys"][0]
        ulps = torch.arange(-512, 512, device="cuda", dtype=torch.float64)
        base = (thr - 1e-6) / math.sqrt(width)
        x = (base * (1 + ulps * 2.0**-24)).float()[:, None].expand(-1, width)
        norm = torch.linalg.vector_norm(x, dim=-1)
        self.assertTrue((thr / (norm + 1e-6) == 1.0).any(), "no row at r = 1")
        torch.manual_seed(0)
        tiny = torch.randn(1024, width, device="cuda")
        tiny[0::4] *= 1e-30  # all squares underflow
        tiny[1::4, 1:] *= 1e-25  # quotients below 2**-75
        tiny[2::4, ::3] = -0.0
        tiny[3::4, 1:] *= 1e-39  # denormal quotients
        x = torch.cat([x, tiny]).reshape(-1, heads, width).contiguous()
        tangent = torch.randn_like(x)
        tangent[:16] = -0.0
        primals = [x.requires_grad_(True), None]
        self.assert_bitwise(
            forward_backward(
                self._op, primals, [tangent], backend="triton", threshold=thr
            ),
            forward_backward(self.NATIVE, primals, [tangent], threshold=thr),
        )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _clip runs the kernel inside override_kernels and its
        # own body outside it, with the same bits; the kernel's forward
        # launches tell them apart.
        reference = self.torchtitan_reference()
        if reference is None:
            self.skipTest("no torchtitan reference")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.inkling2.attention import _clip

        clip = _scale_positional(_clip)
        primals, tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        with mock.patch.object(kernels, "forward", wraps=kernels.forward) as spy:
            with override_kernels({"inkling2_l2_clip": KERNEL}):
                got = forward_backward(clip, primals, tangents, **kw)
            want = forward_backward(clip, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#11 declares the override point. Before it,
        # torchtitan has no _clip, or one without a scale (the caller scales).
        try:
            from torchtitan.models.inkling2.attention import _clip
        except ImportError:
            return None
        if "scale" not in inspect.signature(_clip).parameters:
            return None
        return _scale_positional(inspect.unwrap(_clip))


if __name__ == "__main__":
    unittest.main()
