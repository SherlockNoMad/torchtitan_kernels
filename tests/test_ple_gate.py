# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.ple_gate``."""

import importlib.util
import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import ple_gate as op
from torchtitan_kernels.kernels.inductor_triton.ple_gate import REGION

# The PLE norms' eps.
EPS = 1e-6

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


def _ple_layers():
    """Each model's PLE layer, built on the meta device, by model dim."""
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
            layers[ple.dim] = ple.build()
    return layers


class _Method(torch.nn.Module):
    """``method(module, *args)``, so ``functional_call`` swaps its parameters."""

    def __init__(self, module, method):
        super().__init__()
        self.module = module
        self.method = method

    def forward(self, *args):
        return self.method(self.module, *args)


class TestPLEGate(OpContract, unittest.TestCase):
    OP = staticmethod(op.ple_gate)
    NATIVE = staticmethod(op.native_ple_gate)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The three norm weights.
    NON_TOKEN_PRIMALS = (3, 4, 5)

    def scalars(self, case):
        return {"eps": EPS}

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        channels = dims["S"] * dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        key_TC = torch.randn(num_tokens, channels, **kw).requires_grad_(True)
        x_TC = (4 * torch.randn(num_tokens, channels, **kw)).requires_grad_(True)
        value_TD = torch.randn(num_tokens, dims["D"], **kw).requires_grad_(True)
        # Offset norm weights are zero-initialized; trained ones are small.
        weights_C = [
            (0.1 * torch.randn(channels, **kw)).requires_grad_(True) for _ in range(3)
        ]
        tangents = [torch.randn(num_tokens, channels, **kw) for _ in range(2)]
        return [key_TC, x_TC, value_TD, *weights_C], tangents

    def unsupported_inputs(self, backend):
        primals = self.make_inputs(CASES[0])[0]
        key_TC, x_TC, value_TD, *weights_C = primals
        other_dim = self.make_inputs((64, {"S": 4, "D": 1024}))[0]
        return [
            [p.float() for p in primals],
            [key_TC.t().contiguous().t(), x_TC, value_TD, *weights_C],
            other_dim,  # no model's D
            # Inductor compiles each symbolic size as >= 2.
            [key_TC[:1], x_TC[:1], value_TD[:1], *weights_C],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Past 2^31 / C tokens the [T, C] tensors
        # span 2^31 elements, past the int32 guards; the int64 copies run from
        # there to 1M tokens.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            channels = dims["S"] * dims["D"]
            for num_tokens in (2**31 // channels + 1, 2**20):
                primals = [
                    torch.empty(num_tokens, channels, **kw),
                    torch.empty(num_tokens, channels, **kw),
                    torch.empty(num_tokens, dims["D"], **kw),
                    *[torch.empty(channels, **kw) for _ in range(3)],
                ]
                with self.subTest(dims=dims, num_tokens=num_tokens):
                    self.assertEqual(
                        REGION.specialization(primals, eps=EPS),
                        f"bf16_{dims['D']}_int64_indexing",
                    )

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's sums (the norms' over D, the score's, the
        # weight gradients' over tokens) add in their own order. Outputs and
        # gradients agree within two bf16 ulps of each tensor's largest entry
        # (entries near 0 come from sums that cancel).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                got = forward_backward(
                    op.ple_gate, primals, tangents, backend="inductor_triton", eps=EPS
                )
                want = forward_backward(op.native_ple_gate, primals, tangents, eps=EPS)
                for g, w in zip(got, want, strict=True):
                    atol = 2**-6 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=2**-7, atol=atol)

    def _reference(self, method):
        """``method(ple_layer, key_TC, x_TC, value_TD)`` with native's signature."""
        layers = _ple_layers()

        def reference(
            key_TC,
            x_TC,
            value_TD,
            norm_key_weight_C,
            norm_query_weight_C,
            norm_conv_weight_C,
            *,
            eps,
        ):
            layer = layers[value_TD.shape[-1]]
            # torchtitan reads the eps from the norms.
            for norm in (layer.norm_key, layer.norm_query, layer.norm_conv):
                self.assertEqual(eps, norm.eps)
            return torch.func.functional_call(
                _Method(layer, method),
                {
                    "module.norm_key.weight": norm_key_weight_C,
                    "module.norm_query.weight": norm_query_weight_C,
                    "module.norm_conv.weight": norm_conv_weight_C,
                },
                (key_TC, x_TC, value_TD),
            )

        return reference

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.embedding import PLELayer

        return self._reference(inspect.unwrap(PLELayer.gate))

    @unittest.skipIf(importlib.util.find_spec("vllm") is None, "vllm not installed")
    def test_native_matches_rl_generator(self):
        from torchtitan.rl.generator.vllm.model.ple import VLLMPLELayer

        score = inspect.unwrap(VLLMPLELayer._decode_score)
        gate = inspect.unwrap(VLLMPLELayer._decode_gate)
        reference = self._reference(
            lambda layer, key_TC, x_TC, value_TD: gate(
                layer, score(layer, key_TC, x_TC), value_TD
            )
        )
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                self.assert_bitwise(
                    forward_backward(self.NATIVE, primals, tangents, **kw),
                    forward_backward(reference, primals, tangents, **kw),
                )


if __name__ == "__main__":
    unittest.main()
