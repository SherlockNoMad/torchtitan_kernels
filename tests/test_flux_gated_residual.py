# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_gated_residual``."""

import functools
import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import flux_gated_residual as op

KERNEL = "torchtitan_kernels.interfaces.flux_gated_residual.flux_gated_residual"


def _site(dims):
    return (dims["L"], dims["D"], dims["chunks"])


# (images, tokens per image, hidden size, modulation chunks): every call
# site's dims at a few batch sizes, then shapes no recipe uses (the last
# with enough tokens per image that ATen splits the gate's sums across CTAs).
CASES = [
    (b, *site)
    for site in dict.fromkeys(_site(dims) for dims in op.MODEL_DIMS.values())
    for b in (4, 3, 1)
] + [(3, 129, 3072, 6), (5, 7, 512, 3), (2, 2, 1536, 3), (2, 1100, 1536, 3)]


def _positional(fn):
    """``fn`` with ``gate_B1D`` positional, as the contract passes primals;
    torchtitan passes it by keyword."""

    @functools.wraps(fn)
    def call(x_BLD, y_BLD, gate_B1D, **kwargs):
        return fn(x_BLD, y_BLD, gate_B1D=gate_B1D, **kwargs)

    return call


class TestFluxGatedResidual(OpContract, unittest.TestCase):
    OP = staticmethod(_positional(op.flux_gated_residual))
    NATIVE = staticmethod(_positional(op.native_flux_gated_residual))
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (max(1, num_tokens // dims["L"]), *_site(dims))

    def make_inputs(self, case, seed=0):
        num_images, seq_len, dim, chunks = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        x_BLD = torch.randn(num_images, seq_len, dim, **kw)
        y_BLD = torch.randn(num_images, seq_len, dim, **kw)
        # The gate is the last chunk of a modulation output.
        mod_BM = torch.randn(num_images, chunks * dim, **kw)
        gate_B1D = mod_BM[:, None, :].chunk(chunks, dim=-1)[-1]
        primals = [t.requires_grad_(True) for t in (x_BLD, y_BLD, gate_B1D)]
        return primals, [torch.randn(num_images, seq_len, dim, **kw)]

    def unsupported_inputs(self, backend):
        (x_BLD, y_BLD, gate_B1D), _ = self.make_inputs(CASES[0])
        return [
            [x_BLD.float(), y_BLD.float(), gate_B1D.float()],
            [x_BLD, y_BLD, gate_B1D.half()],
            [x_BLD, y_BLD.transpose(1, 2).contiguous().transpose(1, 2), gate_B1D],
            [x_BLD[..., :500], y_BLD[..., :500], gate_B1D[..., :500]],  # D < 512
            [x_BLD[..., :-2], y_BLD[..., :-2], gate_B1D[..., :-2]],  # D % 4 != 0
            [x_BLD[:, :1], y_BLD[:, :1], gate_B1D],  # L = 1: no sum
            [x_BLD, y_BLD, gate_B1D[:1]],
        ]

    def test_triton_sliced_tangent(self):
        # The last double block's outputs are concatenated into the single
        # blocks' joint stream, so their gradients are slices of the concat's.
        case = (3, 256, 3072, 6)
        primals, (tangent,) = self.make_inputs(case)
        tangent = torch.cat([torch.randn_like(tangent[:, :7]), tangent], 1)[:, 7:]
        self.assertFalse(tangent.is_contiguous())
        self.assert_bitwise(
            forward_backward(self._op, primals, [tangent], backend="triton"),
            forward_backward(self.NATIVE, primals, [tangent]),
        )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _gated_residual runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.flux.layers import _gated_residual

        (x_BLD, y_BLD, gate_B1D), tangents = self.make_inputs(CASES[0])
        triton = op._triton_flux_gated_residual
        with mock.patch.object(op, "_triton_flux_gated_residual", wraps=triton) as spy:
            with override_kernels({"flux_gated_residual": KERNEL}):
                got = forward_backward(
                    _positional(_gated_residual), [x_BLD, y_BLD, gate_B1D], tangents
                )
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                _positional(inspect.unwrap(_gated_residual)),
                [x_BLD, y_BLD, gate_B1D],
                tangents,
            ),
        )

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#29 declares the override point; torchtitan
        # without it has no reference. torchtitan.models.flux imports
        # transformers for its text encoders: None without it.
        try:
            from torchtitan.models.flux.layers import _gated_residual
        except ImportError:
            return None
        return _positional(inspect.unwrap(_gated_residual))


if __name__ == "__main__":
    unittest.main()
