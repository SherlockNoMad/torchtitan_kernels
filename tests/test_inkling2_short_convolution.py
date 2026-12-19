# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_short_convolution``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import inkling2_short_convolution as op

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
