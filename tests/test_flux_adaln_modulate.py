# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_adaln_modulate``."""

import functools
import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import flux_adaln_modulate as op
from torchtitan_kernels.kernels.triton.flux_adaln_modulate import kernels

KERNEL = "torchtitan_kernels.interfaces.flux_adaln_modulate.flux_adaln_modulate"


def _site(dims):
    return (dims["L"], dims["D"], dims["chunks"], dims.get("text_L", 0))


# (images, tokens per image, hidden size, modulation chunks, text tokens
# before x in the joint stream): every call site's dims at a few batch sizes.
CASES = [
    (b, *site)
    for site in dict.fromkeys(_site(dims) for dims in op.MODEL_DIMS.values())
    for b in (4, 3, 1)
]


def _positional(fn):
    """``fn`` with ``scale_B1D`` and ``shift_B1D`` positional, as the contract
    passes primals; torchtitan passes them by keyword."""

    @functools.wraps(fn)
    def call(x_BLD, scale_B1D, shift_B1D, **kwargs):
        return fn(x_BLD, scale_B1D=scale_B1D, shift_B1D=shift_B1D, **kwargs)

    return call


class TestFluxAdalnModulate(OpContract, unittest.TestCase):
    OP = staticmethod(_positional(op.flux_adaln_modulate))
    NATIVE = staticmethod(_positional(op.native_flux_adaln_modulate))
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (max(1, num_tokens // dims["L"]), *_site(dims))

    def make_inputs(self, case, seed=0):
        num_images, seq_len, dim, chunks, text_len = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # The last layer's x is the image part of the joint stream.
        joint_BLD = torch.randn(num_images, text_len + seq_len, dim, **kw)
        x_BLD = joint_BLD[:, text_len:]
        # Shift and scale are the first two chunks of a modulation output.
        mod_BM = 0.5 * torch.randn(num_images, chunks * dim, **kw)
        shift_B1D, scale_B1D = mod_BM[:, None, :].chunk(chunks, dim=-1)[:2]
        primals = [t.requires_grad_(True) for t in (x_BLD, scale_B1D, shift_B1D)]
        return primals, [torch.randn(num_images, seq_len, dim, **kw)]

    def unsupported_inputs(self, backend):
        (x_BLD, scale_B1D, shift_B1D), _ = self.make_inputs((2, 64, 1536, 6, 0))
        return [
            [x_BLD.float(), scale_B1D.float(), shift_B1D.float()],
            # D not a multiple of 512: threads hold different numbers of
            # vectors in ATen's LayerNorm.
            self.make_inputs((2, 64, 640, 6, 0))[0],
            [x_BLD.mT.contiguous().mT, scale_B1D, shift_B1D],  # D not unit-stride
        ]

    def test_triton_several_ctas(self):
        # From 1021 tokens per image ATen splits the sums over L across CTAs
        # (no Flux call site has that many).
        primals, tangents = self.make_inputs((2, 1100, 1536, 3, 0))
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(type(self).NATIVE, primals, tangents),
        )

    def test_triton_constant_rows(self):
        # A constant row has variance 0 (rstd = rsqrt(eps)); a zero row also
        # has mean 0.
        primals, tangents = self.make_inputs((3, 256, 3072, 6, 0))
        with torch.no_grad():
            primals[0][0] = 0.0
            primals[0][1] = primals[0][1, :, :1]
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(type(self).NATIVE, primals, tangents),
        )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _adaln_modulate runs the kernel inside override_kernels
        # (the op's default backend) and its own body outside it. Both give
        # the same bits, so count the kernel's forward calls.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan reference")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.flux.layers import _adaln_modulate

        fn = _positional(_adaln_modulate)
        primals, tangents = self.make_inputs(CASES[0])
        with mock.patch.object(kernels, "forward", wraps=kernels.forward) as spy:
            with override_kernels({"flux_adaln_modulate": KERNEL}):
                got = forward_backward(fn, primals, tangents)
            want = forward_backward(fn, primals, tangents)
        spy.assert_called_once()
        self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#27 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.flux.layers import _adaln_modulate
        except ImportError:
            return None
        return _positional(inspect.unwrap(_adaln_modulate))


if __name__ == "__main__":
    unittest.main()
