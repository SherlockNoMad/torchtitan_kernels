# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.inkling2_dynamic_convolution``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import inkling2_dynamic_convolution as op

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
