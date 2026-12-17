# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.muse_spark_attention_qk``."""

import inspect
import math
import unittest

import torch

from contract import forward_backward, OpContract
from rope_inputs import complex_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import muse_spark_attention_qk as op
from torchtitan_kernels.kernels.inductor_triton.muse_spark_attention_qk import REGION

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
    REGION = REGION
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

    def unsupported_inputs(self, backend):
        case = (64, op.MODEL_DIMS["Muse Spark 816B-A42B (TP8)"], "sliding_window")
        qkv_TC, positions_T, cache_PF = self.make_inputs(case)[0]
        return [
            [qkv_TC, None, cache_PF],
            [qkv_TC, positions_T.int(), cache_PF],
            [qkv_TC.half(), positions_T, cache_PF],
            [qkv_TC.float(), positions_T, cache_PF],
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, *case[1:]))[0],
        ]

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's RMSNorms sum in their own order. Outputs and
        # gradient agree to bf16 rounding, relative to each one's largest
        # entry (gradients near 0 cancel).
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got = forward_backward(
                    op.muse_spark_attention_qk,
                    primals,
                    tangents,
                    backend="inductor_triton",
                    **kw,
                )
                want = forward_backward(
                    op.native_muse_spark_attention_qk, primals, tangents, **kw
                )
                for g, w in zip(got, want, strict=True):
                    atol = 2**-8 * w.abs().max().item()
                    torch.testing.assert_close(g, w, rtol=2**-6, atol=atol)

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens, a qkv of 2^31 elements or
        # more overflows the int32 specializations' indexing, a guard they
        # check, so the int64 ones run (at TP8 qkv stays under it).
        num_tokens = 2**20
        for layer, name in [("sliding_window", "bf16_rope"), ("global", "bf16_global")]:
            for dims in op.MODEL_DIMS.values():
                case = (num_tokens, dims, layer)
                qkv_TC = torch.empty(
                    num_tokens,
                    (dims["N"] + 2 * dims["K"]) * dims["H"],
                    device="meta",
                    dtype=torch.bfloat16,
                )
                positions_T = cache_PF = None
                if layer == "sliding_window":
                    positions_T = torch.empty(
                        num_tokens, device="meta", dtype=torch.int64
                    )
                    cache_PF = torch.empty(
                        MAX_CONTEXT_LENGTH,
                        dims["H"] // 2,
                        device="meta",
                        dtype=torch.complex64,
                    )
                want = f"{name}_{qkv_TC.shape[1]}" + (
                    "_int64_indexing" if qkv_TC.numel() >= 2**31 else ""
                )
                with self.subTest(layer=layer, dims=dims):
                    self.assertEqual(
                        REGION.specialization(
                            [qkv_TC, positions_T, cache_PF], **self.scalars(case)
                        ),
                        want,
                    )


if __name__ == "__main__":
    unittest.main()
