# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_apply_rope``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import flux_apply_rope as op
from torchtitan_kernels.kernels.inductor_triton.flux_apply_rope import recipe, REGION

KERNEL = "torchtitan_kernels.interfaces.flux_apply_rope.flux_apply_rope"

# (num_images, seq_len, num_heads, head_dim, freqs_cis dtype): every recipe's
# dims (bf16 freqs, as FSDP casts them) at a few image counts, the same with
# EmbedND's fp32 freqs, then shapes no recipe uses.
CASES = list(
    dict.fromkeys(
        (b, seq_len, dims["H"], dims["K"], dtype)
        for dims in op.MODEL_DIMS.values()
        for b, seq_len in ((4, dims["L"]), (3, 129), (2, 2))
        for dtype in (torch.bfloat16, torch.float32)
    )
) + [(5, 7, 3, 128, torch.bfloat16), (2, 33, 2, 128, torch.float32)]


_BF16 = dict(device="cuda", dtype=torch.bfloat16)


def _with_signed_zeros(x):
    # Exact zeros of both signs, which a sum's order and its zero-init can
    # turn into the other sign.
    x.view(-1)[::7] = 0.0
    x.view(-1)[3::7] = -0.0
    return x


class TestFluxApplyRope(OpContract, unittest.TestCase):
    OP = staticmethod(op.flux_apply_rope)
    NATIVE = staticmethod(op.native_flux_apply_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        # A recipe varies the images per microbatch; each has L tokens.
        num_images = max(2, num_tokens // dims["L"])
        return (num_images, dims["L"], dims["H"], dims["K"], torch.bfloat16)

    def make_inputs(self, case, seed=0):
        num_images, seq_len, num_heads, head_dim, freqs_dtype = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        shape = (num_images, seq_len, num_heads, head_dim)
        # Contiguous, as Flux's QKNorm (and the double blocks' text-image
        # concat) writes the queries and keys.
        xq, xk = (_with_signed_zeros(torch.randn(shape, **kw)) for _ in range(2))
        freqs_cis = recipe.flux_freqs_cis(num_images, seq_len, head_dim, freqs_dtype)
        tangents = [_with_signed_zeros(torch.randn(shape, **kw)) for _ in range(2)]
        return [xq.requires_grad_(True), xk.requires_grad_(True), freqs_cis], tangents

    def torchtitan_reference(self):
        # The kernel override point is SherlockNoMad/torchtitan#25's (the
        # function is the same before it). torchtitan.models.flux imports
        # transformers for its text encoders: None without it.
        try:
            from torchtitan.models.flux.layers import apply_rope
        except ImportError:
            return None
        return inspect.unwrap(apply_rope)

    def unsupported_inputs(self, backend):
        (xq, xk, freqs_cis), _ = self.make_inputs((4, 64, 4, 128, torch.bfloat16))
        small_xq, small_xk, small_freqs = self.make_inputs(
            (4, 64, 4, 64, torch.bfloat16)
        )[0]
        unsupported = [
            [xq.half(), xk.half(), freqs_cis],
            [xq, xk, freqs_cis.half()],
            [xq.transpose(1, 2).contiguous().transpose(1, 2), xk, freqs_cis],
            [xq, xk[:, :, :2], freqs_cis],  # xq and xk differ
            # The head dim compiles as Flux's 128.
            [small_xq, small_xk, small_freqs],
        ]
        if backend == op.Backend.TRITON.value:
            return unsupported + [
                [xq[:0], xk[:0], freqs_cis[:0]],  # no tokens
                # A gradient the kernels would drop.
                [xq, xk, freqs_cis.detach().requires_grad_(True)],
            ]
        # Inductor compiles each symbolic size as >= 2.
        return unsupported + [
            self.make_inputs((1, 64, 4, 128, torch.bfloat16))[0],
            self.make_inputs((4, 64, 1, 128, torch.bfloat16))[0],
        ]

    def test_triton_bitwise_sweep(self):
        # What the contract's cases don't hold: B, L or H of 1 (which
        # inductor_triton doesn't take, so they can't be CASES), each
        # head-block width (H = 0, 4, 2 and 1 mod 8), inputs and output
        # gradients from 2^-120 to 2^120 (fp32 denormal products) with signed
        # zeros, random matrices with signed zeros, all -0 output gradients,
        # and sliced (non-contiguous) output gradients.
        def wide(shape):
            exponent = torch.randint(-120, 121, shape, device="cuda")
            x = torch.randn(shape, device="cuda") * torch.exp2(exponent.float())
            return _with_signed_zeros(x.to(torch.bfloat16))

        for num_images, seq_len, num_heads in [
            (1, 1, 1),
            (1, 7, 24),
            (3, 1, 12),
            (2, 5, 6),
            (2, 9, 5),
            (1, 300, 16),
        ]:
            shape = (num_images, seq_len, num_heads, 128)
            for freqs_dtype in (torch.bfloat16, torch.float32):
                torch.manual_seed(num_heads)
                xq, xk = wide(shape), wide(shape)
                freqs_cis = _with_signed_zeros(
                    torch.randn(num_images, seq_len, 1, 64, 2, 2, device="cuda")
                ).to(freqs_dtype)
                primals = [xq.requires_grad_(True), xk.requires_grad_(True), freqs_cis]
                sliced = torch.randn(
                    num_images, seq_len, num_heads + 1, 128, device="cuda"
                ).to(torch.bfloat16)[:, :, :num_heads]
                for kind, tangents in [
                    ("wide", [wide(shape), wide(shape)]),
                    ("-0", [torch.full(shape, -0.0, **_BF16)] * 2),
                    ("sliced", [sliced, sliced]),
                ]:
                    with self.subTest(shape=shape, freqs=freqs_dtype, tangents=kind):
                        self.assert_bitwise(
                            forward_backward(
                                self._op, primals, tangents, backend="triton"
                            ),
                            forward_backward(self.NATIVE, primals, tangents),
                        )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. flux-dev at 1M tokens is 2^31 elements
        # and more per input; each specialization indexes with int64 and runs
        # them.
        num_images, seq_len, num_heads = 2**20 // 768 + 1, 768, 24
        kw = dict(device="meta", dtype=torch.bfloat16)
        xq = torch.empty(num_images, seq_len, num_heads, 128, **kw)
        for dtype, name in [
            (torch.bfloat16, "bf16"),
            (torch.float32, "bf16_fp32_freqs"),
        ]:
            freqs_cis = torch.empty(
                num_images, seq_len, 64, 2, 2, device="meta", dtype=dtype
            ).unsqueeze(2)
            self.assertEqual(REGION.specialization([xq, xq, freqs_cis]), name)

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's apply_rope runs the default backend (triton) inside
        # override_kernels and its own body outside it, with the same bits.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan reference")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.flux.layers import apply_rope

        # apply_rope exists before SherlockNoMad/torchtitan#25 too, so a
        # reference alone doesn't mean the override point is declared:
        # @kernel_override wraps it (functools.wraps sets __wrapped__).
        if not hasattr(apply_rope, "__wrapped__"):
            self.skipTest("flux_apply_rope is not declared in this torchtitan")
        primals, tangents = self.make_inputs((4, 64, 4, 128, torch.bfloat16))
        triton = op._triton_flux_apply_rope
        with mock.patch.object(op, "_triton_flux_apply_rope", wraps=triton) as spy:
            with override_kernels({"flux_apply_rope": KERNEL}):
                got = forward_backward(apply_rope, primals, tangents)
            want = forward_backward(apply_rope, primals, tangents)
        spy.assert_called_once()
        self.assert_bitwise(got, want)


if __name__ == "__main__":
    unittest.main()
