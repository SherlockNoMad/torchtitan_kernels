# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_short_convolution``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import inkling2_short_convolution as op
from torchtitan_kernels.kernels.triton.inkling2_short_convolution import kernels

KERNEL = (
    "torchtitan_kernels.interfaces.inkling2_short_convolution"
    ".inkling2_short_convolution"
)

# (num_tokens, channels, taps): every model's dims at a few token counts.
CASES = list(
    dict.fromkeys(
        (t, dims["D"], dims["K"])
        for dims in op.MODEL_DIMS.values()
        for t in (256, 129, 2)
    )
)


def _document_positions(num_tokens):
    """Packed documents of random lengths, some shorter than the K taps; the
    first continues from the previous microbatch."""
    positions = []
    start = 5
    while len(positions) < num_tokens:
        length = int(torch.randint(1, 40, ()))
        positions.extend(range(start, start + length))
        start = 0
    return torch.tensor(positions[:num_tokens], device="cuda")


class TestInkling2ShortConvolution(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_short_convolution)
    NATIVE = staticmethod(op.native_inkling2_short_convolution)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_DCK

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims["D"], dims["K"])

    def batch_splits(self, primals):
        # The convolution mixes tokens within a document: split at document
        # starts.
        positions_T = primals[2]
        starts = (positions_T == 0).nonzero().flatten().tolist()
        return [k for k in starts if 2 <= k < positions_T.numel()]

    def make_inputs(self, case, seed=0):
        num_tokens, channels, taps = case
        torch.manual_seed(seed)
        x_TD = torch.randn(num_tokens, channels, device="cuda", dtype=torch.bfloat16)
        # An fp32 parameter that FSDP leaves fp32; trained taps are larger
        # than the init's.
        weight_DCK = 0.5 * torch.randn(channels, 1, taps, device="cuda")
        positions_T = _document_positions(num_tokens)
        primals = [x_TD.requires_grad_(True), weight_DCK.requires_grad_(True)]
        tangent_TD = torch.randn_like(x_TD)
        return [*primals, positions_T], [tangent_TD]

    def unsupported_inputs(self, backend):
        (x_TD, weight_DCK, positions_T), _ = self.make_inputs((64, 256, 4))
        (_, weight_DC3, _), _ = self.make_inputs((64, 256, 3))
        return [
            [x_TD.float(), weight_DCK, positions_T],
            [x_TD, weight_DCK.bfloat16(), positions_T],
            [x_TD, weight_DC3, positions_T],
            [x_TD, weight_DCK, positions_T.int()],
            [x_TD.t().contiguous().t(), weight_DCK, positions_T],
        ]

    def test_triton_row_pieces(self):
        # From 29128 tokens at D = 4608, ATen's weight-gradient sum over the
        # fp32 [T, D * K] products splits into row pieces whose byte offsets
        # fit in 32 bits, and adds their sums in order.
        primals, tangents = self.make_inputs((29200, 4608, 4))
        self.assertGreater(len(kernels.row_pieces(29200, 4608 * 4, element_size=4)), 1)
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(op.native_inkling2_short_convolution, primals, tangents),
        )

    def test_triton_row_piece_runs(self):
        # At 58255 tokens and D = 4608 the row pieces are 29127, 14564 and
        # 14564 rows: the backward launches the first alone, then the other
        # two together, whose sums must go onto the first one at a time, as
        # ATen adds them (they were added to each other first).
        if torch.cuda.mem_get_info()[0] < 40 * 2**30:
            self.skipTest("needs 40 GiB of free GPU memory")
        num_tokens = 58255
        runs = kernels._piece_runs(num_tokens, 4608, torch.device("cuda"))
        self.assertEqual(
            [(n, pieces) for _, n, pieces, _ in runs], [(29127, 1), (14564, 2)]
        )
        primals, tangents = self.make_inputs((num_tokens, 4608, 4))
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(op.native_inkling2_short_convolution, primals, tangents),
        )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _local_short_convolution runs the kernel inside
        # override_kernels and its own body outside it. Both give the same
        # bits, so count the kernel's forward launches.
        reference = self.torchtitan_reference()
        if reference is None:
            self.skipTest("no torchtitan reference")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.inkling2.attention import _local_short_convolution

        primals, tangents = self.make_inputs(CASES[0])
        with mock.patch.object(kernels, "forward", wraps=kernels.forward) as spy:
            with override_kernels({"inkling2_short_convolution": KERNEL}):
                got = forward_backward(_local_short_convolution, primals, tangents)
            forward_backward(_local_short_convolution, primals, tangents)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(op.native_inkling2_short_convolution, primals, tangents),
        )

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#9 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.inkling2.attention import _local_short_convolution
        except ImportError:
            return None
        return inspect.unwrap(_local_short_convolution)


if __name__ == "__main__":
    unittest.main()
