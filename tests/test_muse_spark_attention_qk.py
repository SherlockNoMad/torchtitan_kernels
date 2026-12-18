# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_attention_qk``."""

import inspect
import math
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from rope_inputs import complex_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import muse_spark_attention_qk as op

NORM_EPS = 1e-5
_SCALE_QUERY_NUMERATOR = 43.7840518911

# Layers: sliding-window layers rotate with RoPE; global layers don't. Only
# the debug flavor's global layers use position temperature (floor and query
# scales); a case at its dims covers that branch.
_LAYERS = {
    "sliding_window": dict(rope=True, temperature=(None, None)),
    "global": dict(rope=False, temperature=(None, None)),
    "global_with_temperature": dict(rope=False, temperature=(32.0, 0.125)),
}
_DEBUG_DIMS = {"N": 8, "K": 4, "H": 32}

# (num_tokens, dims, layer): every model's dims at a few token counts, on
# both kinds of layer, then the position-temperature branch.
CASES = [
    (t, dims, layer)
    for dims in op.MODEL_DIMS.values()
    for t in (256, 129, 2)
    for layer in ("sliding_window", "global")
] + [(t, _DEBUG_DIMS, "global_with_temperature") for t in (256, 2)]


class TestMuseSparkAttentionQK(OpContract, unittest.TestCase):
    OP = staticmethod(op.muse_spark_attention_qk)
    NATIVE = staticmethod(op.native_muse_spark_attention_qk)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # the cache, indexed by position

    def model_case(self, model, dims, num_tokens):
        # The RoPE layers.
        return (num_tokens, dims, "sliding_window")

    def make_inputs(self, case, seed=0):
        num_tokens, dims, layer = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_heads, num_kv_heads, head_dim = dims["N"], dims["K"], dims["H"]
        qkv_TC = torch.randn(
            num_tokens, (num_heads + 2 * num_kv_heads) * head_dim, **kw
        ).requires_grad_(True)
        cache_PF = complex_cache(head_dim) if _LAYERS[layer]["rope"] else None
        tangents = [
            torch.randn(num_tokens, num_heads, head_dim, **kw),
            torch.randn(num_tokens, num_kv_heads, head_dim, **kw),
            torch.randn(num_tokens, num_kv_heads, head_dim, **kw),
        ]
        return [qkv_TC, packed_positions(num_tokens), cache_PF], tangents

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too. CASES[0] is a RoPE layer.
        (qkv_TC, positions_T, cache_PF), tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        native = op.native_muse_spark_attention_qk
        # positions_T at stride 2, interleaved with other valid positions: read
        # as contiguous, token t would take the buffer's element t instead.
        strided_T = torch.stack([positions_T, positions_T.flip(0)], dim=-1)[:, 0]
        for name, primals, tangents_, uses_native in [
            ("model case", [qkv_TC, positions_T, cache_PF], tangents, False),
            (
                "fp32",
                [qkv_TC.float(), positions_T, cache_PF],
                [t.float() for t in tangents],
                True,
            ),
            (
                "column-major",
                [qkv_TC.t().contiguous().t(), positions_T, cache_PF],
                tangents,
                True,
            ),
            ("int32 positions", [qkv_TC, positions_T.int(), cache_PF], tangents, True),
            ("strided positions", [qkv_TC, strided_T, cache_PF], tangents, True),
            (
                "cache gradient",
                [qkv_TC, positions_T, cache_PF.detach().requires_grad_(True)],
                tangents,
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_muse_spark_attention_qk", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents_, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents_, **kw)
                )

    def test_triton_without_positions(self):
        # RoPE without positions rotates token t by the cache's row t.
        case = (129, op.MODEL_DIMS["Muse Spark 816B-A42B (TP8)"], "sliding_window")
        (qkv_TC, _, cache_PF), tangents = self.make_inputs(case)
        primals = [qkv_TC, None, cache_PF]
        kw = self.scalars(case)
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(self.NATIVE, primals, tangents, **kw),
        )

    def scalars(self, case):
        _, dims, layer = case
        floor_scale, query_scale = _LAYERS[layer]["temperature"]
        return dict(
            heads_per_kv=dims["N"] // dims["K"],
            head_dim=dims["H"],
            norm_eps=NORM_EPS,
            scale_query_by=_SCALE_QUERY_NUMERATOR / math.sqrt(dims["H"]),
            position_temperature_floor_scale=floor_scale,
            position_temperature_query_scale=query_scale,
        )

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.muse_spark.flavors import build_model_config
        from torchtitan.models.muse_spark.model import MuseSparkAttention

        def attention_config(flavor, layer_id):
            model = build_model_config(
                flavor,
                parallelism=ParallelismConfig(),
                seq_len=MAX_CONTEXT_LENGTH,
            )
            return model.layers[layer_id].attention

        # 816B-A42B: layer 0 is sliding-window, layer 1 global. The debug
        # flavor's layer 3 is global with position temperature. The method
        # reads no weights (the q/k norms have none), so they stay on meta.
        configs = {
            "sliding_window": attention_config("816B-A42B", 0),
            "global": attention_config("816B-A42B", 1),
            "global_with_temperature": attention_config("debugmodel", 3),
        }
        with torch.device("meta"):
            modules = {layer: config.build() for layer, config in configs.items()}
        method = inspect.unwrap(MuseSparkAttention._prepare_query_key_value)

        def reference(qkv_TC, positions_T, cache_PF, **config):
            if cache_PF is not None:
                layer = "sliding_window"
            elif config["position_temperature_floor_scale"] is None:
                layer = "global"
            else:
                layer = "global_with_temperature"
            attention = modules[layer]
            # The module computes what the keyword arguments describe.
            self.assertEqual(
                (
                    attention.qkv_linear.heads_per_kv,
                    attention.qkv_linear.head_dim,
                    attention.q_norm.eps,
                    attention.scale_query_by,
                    attention.position_temperature_floor_scale,
                    attention.position_temperature_query_scale,
                ),
                tuple(config.values()),
            )
            if cache_PF is not None:
                attention.rope.cache = cache_PF
            return method(attention, qkv_TC, positions_T)

        return reference


if __name__ == "__main__":
    unittest.main()
