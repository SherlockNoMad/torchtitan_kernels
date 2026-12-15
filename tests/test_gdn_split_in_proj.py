# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gdn_split_in_proj``."""

import inspect
import unittest

import torch

from contract import HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import gdn_split_in_proj as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


def _split_sizes(dims):
    """``GDN.Config.in_proj_split_sizes``: one key head's q, k, v, z, a, b."""
    heads_per_key = dims["H"] // dims["G"]
    value_dim = heads_per_key * dims["V"]
    return [dims["K"], dims["K"], value_dim, value_dim, heads_per_key, heads_per_key]


class TestGdnSplitInProj(OpContract, unittest.TestCase):
    OP = staticmethod(op.gdn_split_in_proj)
    NATIVE = staticmethod(op.native_gdn_split_in_proj)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        split_sizes = _split_sizes(dims)
        num_channels = dims["G"] * sum(split_sizes)
        qkv_channels = 2 * dims["G"] * dims["K"] + dims["H"] * dims["V"]
        projected_TC = torch.randn(num_tokens, num_channels, **kw).requires_grad_(True)
        tangents = [
            torch.randn(num_tokens, qkv_channels, **kw),
            torch.randn(num_tokens, dims["H"], **kw),
            torch.randn(num_tokens, dims["H"], **kw),
            torch.randn(num_tokens, dims["H"], dims["V"], **kw),
        ]
        return [projected_TC, split_sizes, dims["V"]], tangents

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.gdn import _split_in_proj_with_grad

        return inspect.unwrap(_split_in_proj_with_grad)

    def test_native_matches_torchtitan_no_grad(self):
        # The generator's no-grad split: the same function, compiled separately.
        if not HAS_TORCHTITAN:
            self.skipTest("torchtitan is not installed")
        from torchtitan.models.common.attention.gdn import _split_in_proj_no_grad

        reference = inspect.unwrap(_split_in_proj_no_grad)
        for case in self.CASES:
            with self.subTest(case=case), torch.no_grad():
                primals, _ = self.make_inputs(case)
                self.assert_bitwise(self.NATIVE(*primals), reference(*primals))


if __name__ == "__main__":
    unittest.main()
