# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_dynamic_convolution``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import inkling2_dynamic_convolution as op
from torchtitan_kernels.kernels.triton.inkling2_dynamic_convolution import kernels

KERNEL = (
    "torchtitan_kernels.interfaces.inkling2_dynamic_convolution"
    ".inkling2_dynamic_convolution"
)

# (num_tokens, channels, heads, taps, static_KD's dtype): every model's dims at
# a few token counts with FSDP's bf16 parameter, and once with autocast's fp32.
_DIMS = list(dict.fromkeys((d["D"], d["J"], d["K"]) for d in op.MODEL_DIMS.values()))
CASES = [
    (t, *dims, dtype)
    for dims in _DIMS
    for t, dtype in (
        (256, torch.bfloat16),
        (129, torch.bfloat16),
        (2, torch.bfloat16),
        (256, torch.float32),
    )
]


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


class TestInkling2DynamicConvolution(OpContract, unittest.TestCase):
    OP = staticmethod(op.inkling2_dynamic_convolution)
    NATIVE = staticmethod(op.native_inkling2_dynamic_convolution)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # static_KD

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims["D"], dims["J"], dims["K"], torch.bfloat16)

    def batch_splits(self, primals):
        # The convolution mixes tokens within a document: split at document
        # starts.
        positions_T = primals[3]
        starts = (positions_T == 0).nonzero().flatten().tolist()
        return [k for k in starts if 2 <= k < positions_T.numel()]

    def make_inputs(self, case, seed=0):
        num_tokens, channels, heads, taps, static_dtype = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        x_TD = torch.randn(num_tokens, channels, **kw)
        # Zero-initialized; trained taps make the convolution matter.
        static_KD = 0.5 * torch.randn(taps, channels, device="cuda")
        # A linear's [T, J * K] output, unflattened.
        taps_TJK = 0.5 * torch.randn(num_tokens, heads * taps, **kw)
        taps_TJK = taps_TJK.unflatten(-1, (heads, taps))
        positions_T = _document_positions(num_tokens)
        primals = [
            t.requires_grad_(True) for t in (x_TD, static_KD.to(static_dtype), taps_TJK)
        ]
        return [*primals, positions_T], [torch.randn_like(x_TD)]

    def unsupported_inputs(self, backend):
        case = (64, 1024, 8, 4, torch.bfloat16)
        (x_TD, static_KD, taps_TJK, positions_T), _ = self.make_inputs(case)
        (x_TD3, static_3D, taps_TJ3, _), _ = self.make_inputs(
            (64, 1024, 8, 3, torch.bfloat16)
        )
        (x_TE, static_KE, taps_TIK, _), _ = self.make_inputs(
            (64, 768, 8, 4, torch.bfloat16)
        )
        return [
            [x_TD.float(), static_KD, taps_TJK, positions_T],
            [x_TD, static_KD.half(), taps_TJK, positions_T],
            [x_TD, static_KD, taps_TJK.float(), positions_T],
            [x_TD3, static_3D, taps_TJ3, positions_T],  # K = 3
            [x_TE, static_KE, taps_TIK, positions_T],  # N = 96
            [x_TD, static_KD, taps_TJK, positions_T.int()],
            [x_TD.t().contiguous().t(), static_KD, taps_TJK, positions_T],
            # wk_taps's output before a transpose: no model passes it.
            [
                x_TD,
                static_KD,
                taps_TJK.transpose(1, 2).contiguous().transpose(1, 2),
                positions_T,
            ],
        ]

    def test_triton_row_pieces(self):
        # From 131072 tokens at D = 1024, ATen's static_KD-gradient sum over
        # the fp32 [T, D * K] products splits into row pieces whose byte
        # offsets fit in 32 bits, and adds their sums in fp32 before rounding.
        primals, tangents = self.make_inputs((131100, 1024, 8, 4, torch.bfloat16))
        self.assertGreater(len(kernels.row_pieces(131100, 1024 * 4, element_size=4)), 1)
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(op.native_inkling2_dynamic_convolution, primals, tangents),
        )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _local_dynamic_convolution runs the kernel inside
        # override_kernels and its own body outside it. Both give the same
        # bits, so count the kernel's forward launches.
        reference = self.torchtitan_reference()
        if reference is None:
            self.skipTest("no torchtitan reference")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.inkling2.attention import _local_dynamic_convolution

        primals, tangents = self.make_inputs(CASES[0])
        with mock.patch.object(kernels, "forward", wraps=kernels.forward) as spy:
            with override_kernels({"inkling2_dynamic_convolution": KERNEL}):
                got = forward_backward(_local_dynamic_convolution, primals, tangents)
            forward_backward(_local_dynamic_convolution, primals, tangents)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(op.native_inkling2_dynamic_convolution, primals, tangents),
        )

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#24 declares the override point; torchtitan
        # without it has no reference.
        try:
            from torchtitan.models.inkling2.attention import _local_dynamic_convolution
        except ImportError:
            return None
        return inspect.unwrap(_local_dynamic_convolution)


if __name__ == "__main__":
    unittest.main()
