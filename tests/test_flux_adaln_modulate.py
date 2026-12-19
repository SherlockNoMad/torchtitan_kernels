# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_adaln_modulate``."""

import functools
import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import flux_adaln_modulate as op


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
