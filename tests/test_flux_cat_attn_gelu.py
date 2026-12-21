# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_cat_attn_gelu``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import flux_cat_attn_gelu as op
from torchtitan_kernels.kernels.inductor_triton.flux_cat_attn_gelu import REGION

KERNEL = "torchtitan_kernels.interfaces.flux_cat_attn_gelu.flux_cat_attn_gelu"

# (num_images, seq_len, model dim, MLP hidden dim): every recipe's dims at a
# few image counts, then shapes no recipe uses.
CASES = list(
    dict.fromkeys(
        (b, seq_len, dims["D"], dims["F"])
        for dims in op.MODEL_DIMS.values()
        for b, seq_len in ((4, dims["L"]), (3, 129), (2, 2))
    )
) + [(5, 7, 48, 192), (2, 33, 40, 24)]


def _with_edge_values(x):
    # Exact zeros of both signs and bf16 subnormals, which tanh's flushing
    # and sign handling can change.
    flat = x.view(-1)
    flat[::11] = 0.0
    flat[3::11] = -0.0
    flat[5::11] = 2.0**-130
    flat[7::11] = -(2.0**-127)
    return x


class TestFluxCatAttnGelu(OpContract, unittest.TestCase):
    OP = staticmethod(op.flux_cat_attn_gelu)
    NATIVE = staticmethod(op.native_flux_cat_attn_gelu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        # A recipe varies the images per microbatch; each has L tokens.
        num_images = max(2, num_tokens // dims["L"])
        return (num_images, dims["L"], dims["D"], dims["F"])

    def make_inputs(self, case, seed=0):
        num_images, seq_len, model_dim, hidden_dim = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # The contiguous attention output, and the last F columns of linear1's
        # [B, L, 3 * D + F] output (after q, k and v).
        attn_BLD = torch.randn(num_images, seq_len, model_dim, **kw)
        linear1_BLC = torch.randn(num_images, seq_len, 3 * model_dim + hidden_dim, **kw)
        mlp_BLF = _with_edge_values(linear1_BLC)[..., 3 * model_dim :]
        tangent_BLC = torch.randn(num_images, seq_len, model_dim + hidden_dim, **kw)
        # detach: the view becomes a leaf.
        primals = [attn_BLD.requires_grad_(True), mlp_BLF.detach().requires_grad_(True)]
        return primals, [_with_edge_values(tangent_BLC)]

    def slice_tokens(self, tensors, k):
        # Copies with the same strides and storage offset: a k-image batch's
        # mlp_BLF is also the last F columns of linear1's output, which a
        # dense copy loses.
        copies = []
        for t in tensors:
            t = t[:k]
            end = sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
            buffer = t.new_empty(t.storage_offset() + end)
            copies.append(
                buffer.as_strided(t.shape, t.stride(), t.storage_offset()).copy_(t)
            )
        return copies

    def torchtitan_reference(self):
        # The kernel override point is SherlockNoMad/torchtitan#26's; before
        # it, SingleStreamBlock inlined the concat. torchtitan.models.flux
        # imports transformers for its text encoders: None without it.
        try:
            from torchtitan.models.flux.layers import _cat_attn_and_gelu
        except ImportError:
            return None
        return inspect.unwrap(_cat_attn_and_gelu)

    def unsupported_inputs(self, backend):
        (attn_BLD, mlp_BLF), _ = self.make_inputs((4, 64, 48, 192))
        return [
            [attn_BLD.half(), mlp_BLF.half()],
            [attn_BLD.float(), mlp_BLF.float()],
            # A transposed attention output, or a contiguous MLP input, which
            # the block doesn't pass.
            [attn_BLD.transpose(0, 1).contiguous().transpose(0, 1), mlp_BLF],
            [attn_BLD, mlp_BLF.contiguous()],
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, 64, 48, 192))[0],
            self.make_inputs((4, 1, 48, 192))[0],
        ]

    def test_every_bf16_input_bitwise(self):
        # Every finite bf16 value as an MLP input (GELU's fp32 math, its fmas
        # and tanh's subnormals included), with random output gradients.
        bits_N = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
        values_N = bits_N.view(torch.bfloat16).cuda()
        values_N = values_N[torch.isfinite(values_N)]
        num_images, seq_len, model_dim = 2, 255, 8
        hidden_dim = values_N.numel() // (num_images * seq_len)
        (attn_BLD, mlp_BLF), tangents = self.make_inputs(
            (num_images, seq_len, model_dim, hidden_dim)
        )
        with torch.no_grad():
            mlp_BLF.copy_(values_N.view(num_images, seq_len, hidden_dim))
        self.assert_bitwise(
            forward_backward(
                self._op, [attn_BLD, mlp_BLF], tangents, backend="inductor_triton"
            ),
            forward_backward(
                op.native_flux_cat_attn_gelu, [attn_BLD, mlp_BLF], tangents
            ),
        )

    def test_attn_gradient_is_tangent_slice(self):
        # attn_BLD's gradient is the output gradient's first D columns, a view
        # of it as in eager, also when the gradient arrives in another layout
        # (which the backward kernel copies into its compiled one).
        (attn_BLD, mlp_BLF), (tangent_BLC,) = self.make_inputs((4, 64, 48, 192))
        for name, tangent in [
            ("contiguous", tangent_BLC),
            ("transposed", tangent_BLC.transpose(0, 1).contiguous().transpose(0, 1)),
        ]:
            with self.subTest(name):
                got = forward_backward(
                    self._op, [attn_BLD, mlp_BLF], [tangent], backend="inductor_triton"
                )
                self.assert_bitwise(
                    got,
                    forward_backward(
                        op.native_flux_cat_attn_gelu, [attn_BLD, mlp_BLF], [tangent]
                    ),
                )
                self.assertEqual(got[1].data_ptr(), tangent.data_ptr())
                self.assertEqual(got[1].stride(), tangent.stride())

    def test_int64_indexing(self):
        # Shapes only: meta tensors. flux-dev at 1M tokens is 2^31 elements
        # and more per input; the specialization indexes with int64 and runs
        # them.
        num_images, seq_len, model_dim, hidden_dim = (
            2**20 // 768 + 1,
            768,
            3072,
            12288,
        )
        kw = dict(device="meta", dtype=torch.bfloat16)
        attn_BLD = torch.empty(num_images, seq_len, model_dim, **kw)
        linear1_BLC = torch.empty(num_images, seq_len, 3 * model_dim + hidden_dim, **kw)
        primals = [attn_BLD, linear1_BLC[..., 3 * model_dim :]]
        self.assertEqual(REGION.specialization(primals), "bf16")

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _cat_attn_and_gelu runs the kernel inside
        # override_kernels and its own body outside it. Both give the same
        # bits, so count the region's calls.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan reference")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.flux.layers import _cat_attn_and_gelu

        primals, tangents = self.make_inputs((4, 64, 48, 192))
        with mock.patch.object(
            REGION, "specialization", wraps=REGION.specialization
        ) as specialization:
            with override_kernels({"flux_cat_attn_gelu": KERNEL}):
                got = forward_backward(_cat_attn_and_gelu, primals, tangents)
            forward_backward(_cat_attn_and_gelu, primals, tangents)
        specialization.assert_called_once()
        self.assert_bitwise(
            got, forward_backward(op.flux_cat_attn_gelu, primals, tangents)
        )


if __name__ == "__main__":
    unittest.main()
