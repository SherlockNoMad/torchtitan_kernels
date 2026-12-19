# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.ple_conv``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import ple_conv as op

# The n-gram size, PLE's dilation in every model.
DILATION = 3

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


def _document_positions(num_tokens):
    """Packed documents of random lengths, some shorter than the receptive
    field; the first continues from the previous microbatch."""
    positions = []
    start = 5
    while len(positions) < num_tokens:
        length = int(torch.randint(1, 40, ()))
        positions.extend(range(start, start + length))
        start = 0
    return torch.tensor(positions[:num_tokens], device="cuda")


def _ple_layers():
    """Each model's PLE layer, built on the meta device, by channel count."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.qwen3_8_flash_next.flavors import (
        build_model_config as flash_next_config,
    )
    from torchtitan.models.qwen4.flavors import build_model_config as qwen4_config

    layers = {}
    for config in (
        flash_next_config("125B-A6B-text", parallelism=ParallelismConfig()),
        qwen4_config("35B-A3B", parallelism=ParallelismConfig()),
    ):
        (ple,) = [layer.ple for layer in config.layers if layer.ple is not None]
        with torch.device("meta"):
            layers[ple.dim * ple.num_streams] = ple.build()
    return layers


class _Method(torch.nn.Module):
    """``method(module, *args)``, so ``functional_call`` swaps its parameters."""

    def __init__(self, module, method):
        super().__init__()
        self.module = module
        self.method = method

    def forward(self, *args):
        return self.method(self.module, *args)


class TestPLEConv(OpContract, unittest.TestCase):
    OP = staticmethod(op.ple_conv)
    NATIVE = staticmethod(op.native_ple_conv)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    # The convolution weight.
    NON_TOKEN_PRIMALS = (3,)

    def scalars(self, case):
        return {"dilation": DILATION}

    def batch_splits(self, primals):
        # The convolution mixes tokens within a document: split at document
        # starts.
        document_positions_T = primals[2]
        starts = (document_positions_T == 0).nonzero().flatten().tolist()
        return [k for k in starts if 2 <= k < document_positions_T.numel()]

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        channels, width = dims["C"], dims["W"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        gated_TC = torch.randn(num_tokens, channels, **kw).requires_grad_(True)
        normed_TC = torch.randn(num_tokens, channels, **kw).requires_grad_(True)
        document_positions_T = _document_positions(num_tokens)
        # Zero-initialized; trained weights make the convolution matter.
        conv_weight_C1W = 0.5 * torch.randn(channels, 1, width, **kw)
        conv_weight_C1W.requires_grad_(True)
        primals = [gated_TC, normed_TC, document_positions_T, conv_weight_C1W]
        return primals, [torch.randn(num_tokens, channels, **kw)]

    def unsupported_inputs(self, backend):
        # C not a multiple of 4, more than 8 taps, fp32 and a column-major
        # normed: the triton kernels don't take them.
        primals, _ = self.make_inputs(CASES[0])
        return [
            self.make_inputs((129, {"C": 1022, "W": 4}))[0],
            self.make_inputs((129, {"C": 256, "W": 9}))[0],
            [p.float() if p.is_floating_point() else p for p in primals],
            [primals[0], primals[1].t().contiguous().t(), *primals[2:]],
        ]

    def test_triton_raises_on_long_reach(self):
        # A reach past 64 tokens, (W - 1) * dilation = 66 (a scalar, which
        # unsupported_inputs can't vary).
        primals, _ = self.make_inputs(CASES[0])
        with self.assertRaisesRegex(ValueError, "doesn't cover"):
            self._op(*primals, backend="triton", dilation=22)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.embedding import PLELayer

        layers = _ple_layers()
        conv = inspect.unwrap(PLELayer._conv)

        def reference(
            gated_TC, normed_TC, document_positions_T, conv_weight_C1W, *, dilation
        ):
            layer = layers[gated_TC.shape[-1]]
            # torchtitan reads the dilation from the layer.
            self.assertEqual(dilation, layer.dilation)
            return torch.func.functional_call(
                _Method(layer, conv),
                {"module.conv1d.weight": conv_weight_C1W},
                (gated_TC, normed_TC, document_positions_T),
            )

        return reference


if __name__ == "__main__":
    unittest.main()
