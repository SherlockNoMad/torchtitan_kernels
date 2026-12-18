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
from torchtitan_kernels.kernels.inductor_triton.gdn_split_in_proj import REGION

# (num_tokens, dims): every model's dims at a few token counts, then key head
# counts no model uses.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)] + [
    (7, {"G": 2, "H": 8, "K": 128, "V": 128}),
    (5, {"G": 3, "H": 3, "K": 128, "V": 128}),
]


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
    REGION = REGION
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

    def unsupported_inputs(self, backend):
        # 5 value heads per key head: no model's split_sizes.
        return [self.make_inputs((64, {"G": 2, "H": 10, "K": 128, "V": 128}))[0]]

    def uncovered_inputs(self, backend):
        dims = {"G": 4, "H": 8, "K": 128, "V": 128}
        primals, tangents = self.make_inputs((64, dims))
        projected_TC, split_sizes, value_head_dim = primals
        three_heads = self.make_inputs((64, dict(dims, G=3, H=6)))[1]
        return [
            (
                [projected_TC.half(), split_sizes, value_head_dim],
                [t.half() for t in tangents],
            ),
            # Three of the four key heads: a row stride other than C.
            (
                [projected_TC[:, : 3 * sum(split_sizes)], split_sizes, value_head_dim],
                three_heads,
            ),
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, dims)),
            self.make_inputs((64, dict(dims, G=1, H=2))),
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. The specializations index with int64, so
        # 2^31 elements of projected_TC and more run the same ones, up to 1M
        # tokens. Each model's key heads run the ones that pin them; a TP
        # shard no model has (2 key heads) runs the symbolic ones.
        model_heads = {(d["G"], d["H"] // d["G"]) for d in op.MODEL_DIMS.values()}
        for num_tokens, num_key_heads, heads_per_key in [
            (2**17, 16, 2),
            (2**18, 16, 2),
            (2**12, 4, 3),
            (2**12, 2, 4),
            (2**20, 2, 8),
        ] + [(2**20, g, r) for g, r in sorted(model_heads)]:
            with self.subTest(num_tokens=num_tokens, num_key_heads=num_key_heads):
                dims = {"G": num_key_heads, "H": num_key_heads * heads_per_key}
                split_sizes = _split_sizes(dict(dims, K=128, V=128))
                projected_TC = torch.empty(
                    num_tokens,
                    num_key_heads * sum(split_sizes),
                    device="meta",
                    dtype=torch.bfloat16,
                )
                name = f"bf16_{heads_per_key}_heads_per_key"
                if (num_key_heads, heads_per_key) not in model_heads:
                    name += "_tp"
                elif num_key_heads != 16:
                    name += f"_tp{16 // num_key_heads}"
                self.assertEqual(
                    REGION.specialization([projected_TC, split_sizes, 128]), name
                )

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
