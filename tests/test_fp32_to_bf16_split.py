# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.fp32_to_bf16_split``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import fp32_to_bf16_split as op
from torchtitan_kernels.kernels.inductor_triton.fp32_to_bf16_split import recipe, REGION

# (num_tokens, dims): every model's dims at a few token counts; fewer and
# smaller for a vocab-wide LM head. Then the smallest LM head at as many
# tokens as its out_features, the fewest at which HiMidLoLinear stacks an LM
# head's pieces as columns (hi_mid_columns).
_TP8_LM_HEAD = op.MODEL_DIMS["Muse Spark 816B-A42B (TP8) LM head"]
CASES = [
    (t, dims)
    for dims in op.MODEL_DIMS.values()
    for t in ((256, 2) if dims["O"] > 4096 else (4096, 129, 2))
] + [(_TP8_LM_HEAD["O"], _TP8_LM_HEAD)]


class TestFp32ToBf16Split(OpContract, unittest.TestCase):
    OP = staticmethod(op.fp32_to_bf16_split)
    NATIVE = staticmethod(op.native_fp32_to_bf16_split)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        # HiMidLoLinear stacks along the smaller of tokens and out_features.
        dim = recipe.stack_dim(num_tokens, dims["O"])
        self._layout = (num_tokens, dims["P"], dim)
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            num_features=dims["O"],
            num_pieces=dims["P"],
            dim=dim,
        )
        return primals, [None]  # backward only: no gradient

    def slice_tokens(self, tensors, k):
        # With dim 0 the output is [P * T, O], tokens within each piece: take the
        # first k rows of each piece. Everything else is token-major.
        num_tokens, num_pieces, dim = self._layout
        sliced = []
        for t in tensors:
            if (
                dim == 0
                and isinstance(t, torch.Tensor)
                and len(t) == num_pieces * num_tokens
            ):
                pieces_PTO = t.unflatten(0, (num_pieces, num_tokens))
                sliced.append(pieces_PTO[:, :k].flatten(0, 1))
            else:
                sliced += super().slice_tokens([t], k)
        return sliced

    def unsupported_inputs(self, backend):
        x_TO = torch.randn(64, 256, device="cuda")
        unsupported = [
            [x_TO.bfloat16(), 3, 1],
            [x_TO.t().contiguous().t(), 3, 1],
            [x_TO, 4, 1],
            [x_TO, 3, -1],
        ]
        if backend == "triton":
            unsupported += [
                [x_TO.double(), 3, 1],
                [x_TO.cpu(), 3, 1],
                [x_TO[None], 3, 1],
                [x_TO, 1, 0],
                # A gradient the kernel would drop.
                [x_TO.detach().requires_grad_(True), 3, 1],
            ]
        return unsupported

    def _assert_triton_bitwise(self, x_TO, num_pieces, dim):
        want = op.native_fp32_to_bf16_split(x_TO, num_pieces, dim)
        got = op.fp32_to_bf16_split(x_TO, num_pieces, dim, backend="triton")
        self.assert_bitwise([got], [want])

    def test_triton_every_value_class(self):
        # Random fp32 bit patterns (every exponent, subnormals, +-inf, NaN
        # payloads), then +-0, +-inf, NaN, subnormals and the largest finite
        # values alone, in both stackings with 2 and 3 pieces, at odd sizes:
        # one row, an odd O (one column per tile), partial last programs.
        torch.manual_seed(0)
        inf, nan = float("inf"), float("nan")
        special = torch.tensor(
            [0.0, -0.0, inf, -inf, nan, 1e-45, -1e-45, 1e-39, 3.4e38, -3.4e38],
            device="cuda",
        )
        shapes = [(1, 1), (1, 3), (7, 3), (129, 896), (1001, 160), (3, 25256)]
        for shape in shapes + [(4096, 512)]:
            bits = torch.randint(-(2**31), 2**31, shape, dtype=torch.int64)
            random_bits = bits.int().view(torch.float32).cuda()
            specials = special[torch.randint(0, len(special), shape, device="cuda")]
            for x_TO in (random_bits, specials):
                for num_pieces in (2, 3):
                    for dim in (0, 1):
                        with self.subTest(shape=shape, num_pieces=num_pieces, dim=dim):
                            self._assert_triton_bitwise(x_TO, num_pieces, dim)

    def test_triton_misaligned(self):
        # x one element into its storage: 4-byte aligned, no 16-byte vectors.
        torch.manual_seed(0)
        for num_tokens, num_features in [(16, 512), (4096, 160)]:
            x_TO = torch.randn(num_tokens * num_features + 1, device="cuda")[1:]
            x_TO = x_TO.view(num_tokens, num_features)
            for dim in (0, 1):
                with self.subTest(shape=x_TO.shape, dim=dim):
                    self._assert_triton_bitwise(x_TO, 3, dim)

    def test_triton_int64_indexing(self):
        # Outputs past 2**31 elements (int64 offsets), checked in row chunks
        # against native: an LM head's rows (dim 0) and a router's columns
        # (dim 1) with 2 pieces.
        if torch.cuda.mem_get_info()[0] < 40 * 2**30:
            self.skipTest("needs 40 GiB of free GPU memory")
        torch.manual_seed(0)
        for num_tokens, num_features in [(8193, 2**17), (2**17 + 1, 8192)]:
            x_TO = torch.randn(num_tokens, num_features, device="cuda")
            dim = recipe.stack_dim(num_tokens, num_features)
            got = op.fp32_to_bf16_split(x_TO, 2, dim, backend="triton")
            self.assertGreater(got.numel(), 2**31)
            step = 2**30 // (8 * num_features)
            for start in range(0, num_tokens, step):
                rows = slice(start, start + step)
                want = op.native_fp32_to_bf16_split(x_TO[rows], 2, dim)
                if dim == 0:
                    pieces = got.unflatten(0, (2, num_tokens))[:, rows].flatten(0, 1)
                else:
                    pieces = got[rows]
                with self.subTest(shape=x_TO.shape, start=start):
                    self.assert_bitwise([pieces], [want])
            del x_TO, got

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 2^31 elements or more each
        # specialization indexes with int64 and runs them.
        for (num_tokens, num_features, num_pieces), name in [
            ((2**14, 202048, 2), "hi_mid_rows"),
            ((2**20, 202048, 2), "hi_mid_columns"),
            ((2**20, 25256, 2), "hi_mid_columns_o25256"),
            ((2**20, 896, 3), "hi_mid_lo_columns"),
            ((2**20, 512, 3), "hi_mid_lo_columns"),
        ]:
            x_TO = torch.empty(num_tokens, num_features, device="meta")
            dim = recipe.stack_dim(num_tokens, num_features)
            with self.subTest(name=name, num_features=num_features):
                self.assertEqual(REGION.specialization([x_TO, num_pieces, dim]), name)

    def torchtitan_reference(self):
        from torchtitan.models.common.linear.hi_mid_lo_linear import (
            _split_into_bf16_pieces,
        )

        return inspect.unwrap(_split_into_bf16_pieces)


if __name__ == "__main__":
    unittest.main()
