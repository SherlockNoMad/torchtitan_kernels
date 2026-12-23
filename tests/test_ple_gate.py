# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.ple_gate``."""

import importlib.util
import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import ple_gate as op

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

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take (more than
        # 4 streams, D not a multiple of 8 or below 128, fp32, a column-major
        # key) run native, through the triton backend too.
        native = op.native_ple_gate
        primals, tangents = self.make_inputs(CASES[0])
        fp32 = [p.float() for p in primals], [t.float() for t in tangents]
        column_major = [primals[0].t().contiguous().t(), *primals[1:]], tangents
        odd_cases = [
            (129, {"S": 8, "D": 256}),
            (129, {"S": 4, "D": 1020}),
            (129, {"S": 4, "D": 64}),
        ]
        cases = [(self.make_inputs(case), False) for case in CASES[::3]]
        cases += [(self.make_inputs(case), True) for case in odd_cases]
        cases += [(fp32, True), (column_major, True)]
        kw = self.scalars(CASES[0])
        for i, ((primals, tangents), uses_native) in enumerate(cases):
            with self.subTest(case=i), mock.patch.object(
                op, "native_ple_gate", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_forward_paths(self):
        # Up to 2**15 rows with D <= 3072 the forward stages each row's loads
        # (kernels.forward); other inputs take the loop path. Both paths,
        # forced at the uses' dims and at D with a partial last vector or
        # fewer lanes, forward and backward bitwise with native.
        from torchtitan_kernels.kernels.triton.ple_gate import kernels

        forward = kernels.forward
        cases = [
            (1, {"S": 4, "D": 2560}),
            (3, {"S": 4, "D": 2048}),
            (129, {"S": 4, "D": 2560}),
            (17, {"S": 2, "D": 2880}),
            (17, {"S": 3, "D": 136}),
            (17, {"S": 1, "D": 128}),
            (5, {"S": 4, "D": 3072}),
        ]
        for case in cases:
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            want = forward_backward(op.native_ple_gate, primals, tangents, **kw)
            for staged in (True, False):
                with self.subTest(case=case, staged=staged), mock.patch.object(
                    kernels,
                    "forward",
                    lambda *a, staged=staged, **k: forward(
                        *a, **k, cfg={"staged": staged}
                    ),
                ):
                    got = forward_backward(
                        self._op, primals, tangents, backend="triton", **kw
                    )
                    self.assert_bitwise(got, want)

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
