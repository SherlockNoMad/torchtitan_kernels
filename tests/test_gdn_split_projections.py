# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gdn_split_projections``."""

import inspect
import unittest

import torch

from contract import HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import gdn_split_projections as op
from torchtitan_kernels.kernels.inductor_triton.gdn_split_projections import REGION

# (num_tokens, dims): every model's dims at a few token counts, then each
# model's TP 2 shard (half the key and value heads; TP must divide the
# attention's 2 KV heads), which runs the _tp kernels.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)] + [
    (256, dict(dims, G=dims["G"] // 2, H=dims["H"] // 2))
    for dims in op.MODEL_DIMS.values()
]


def _split_sizes(dims):
    """``GDN.Config.in_proj_split_sizes``: one key head's q, k, v, z, a, b."""
    heads_per_key = dims["H"] // dims["G"]
    value_dim = heads_per_key * dims["V"]
    return [dims["K"], dims["K"], value_dim, value_dim, heads_per_key, heads_per_key]


class TestGdnSplitProjections(OpContract, unittest.TestCase):
    OP = staticmethod(op.gdn_split_projections)
    NATIVE = staticmethod(op.native_gdn_split_projections)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        qkv_channels = 2 * dims["G"] * dims["K"] + dims["H"] * dims["V"]
        gate_channels = dims["H"] * dims["V"] + 2 * dims["H"]
        projection_TQ = torch.randn(num_tokens, qkv_channels, **kw)
        gates_TZ = torch.randn(num_tokens, gate_channels, **kw)
        tangents = [
            torch.randn(num_tokens, qkv_channels, **kw),
            torch.randn(num_tokens, dims["H"], **kw),
            torch.randn(num_tokens, dims["H"], **kw),
            torch.randn(num_tokens, dims["H"], dims["V"], **kw),
        ]
        primals = [
            projection_TQ.requires_grad_(True),
            gates_TZ.requires_grad_(True),
            _split_sizes(dims),
            dims["V"],
        ]
        return primals, tangents

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.gdn import SplitInProjGDN

        return inspect.unwrap(SplitInProjGDN._split_projections_with_grad)

    def uncovered_inputs(self, backend):
        primals, tangents = self.make_inputs(CASES[0])
        projection_TQ, gates_TZ, split_sizes, value_head_dim = primals
        return [
            (
                [projection_TQ.half(), gates_TZ.half(), split_sizes, value_head_dim],
                [t.half() for t in tangents],
            ),
            # Column-major projections.
            (
                [
                    projection_TQ.t().contiguous().t(),
                    gates_TZ.t().contiguous().t(),
                    split_sizes,
                    value_head_dim,
                ],
                tangents,
            ),
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, CASES[0][1])),
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. The specializations index with int64, so
        # a tensor of 2^31 elements or more runs the same one, at TP 1 and in
        # TP shards, up to 1M tokens and beyond.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for model, dims in op.MODEL_DIMS.items():
            name = f"bf16_h{dims['H'] // dims['G']}"
            for num_tokens, tp, suffix in (
                (2**12, 1, ""),
                (2**18, 1, ""),
                (2**20, 1, ""),
                (2**12, 4, "_tp"),
                (2**20, 2, "_tp"),
            ):
                qkv_channels = 2 * dims["G"] * dims["K"] + dims["H"] * dims["V"]
                gate_channels = dims["H"] * dims["V"] + 2 * dims["H"]
                primals = [
                    torch.empty(num_tokens, qkv_channels // tp, **kw),
                    torch.empty(num_tokens, gate_channels // tp, **kw),
                    _split_sizes(dims),
                    dims["V"],
                ]
                with self.subTest(model=model, num_tokens=num_tokens, tp=tp):
                    self.assertEqual(REGION.specialization(primals), name + suffix)

    def test_native_matches_torchtitan_no_grad(self):
        # The generator's no-grad split: the same function, compiled separately.
        if not HAS_TORCHTITAN:
            self.skipTest("torchtitan is not installed")
        from torchtitan.models.qwen3_8_flash_next.gdn import SplitInProjGDN

        reference = inspect.unwrap(SplitInProjGDN._split_projections_no_grad)
        for case in self.CASES:
            with self.subTest(case=case), torch.no_grad():
                primals, _ = self.make_inputs(case)
                self.assert_bitwise(self.NATIVE(*primals), reference(*primals))


if __name__ == "__main__":
    unittest.main()
