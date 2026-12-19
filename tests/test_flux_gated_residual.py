# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_gated_residual``."""

import functools
import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import flux_gated_residual as op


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
