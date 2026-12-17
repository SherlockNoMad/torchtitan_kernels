# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.partial_rope``."""

import dataclasses
import inspect
import unittest

import torch

from contract import OpContract
from rope_inputs import (
    cos_sin_cache,
    MAX_CONTEXT_LENGTH,
    mrope_positions,
    packed_positions,
)
from torchtitan_kernels.interfaces import partial_rope as op
from torchtitan_kernels.kernels.inductor_triton.partial_rope import REGION

MROPE_SECTION = (11, 11, 10)

# (num_tokens, dims, positions): every model's dims at a few token counts,
# with text ([T]) and multimodal ([T, 3]) positions.
CASES = [
    (t, dims, positions)
    for dims in op.MODEL_DIMS.values()
    for t in (256, 129, 2)
    for positions in ("text", "multimodal")
]


class TestPartialRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.partial_rope)
    NATIVE = staticmethod(op.native_partial_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, "text")

    def make_inputs(self, case, seed=0):
        num_tokens, dims, positions_kind = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        head_dim = dims["D"]
        # The q and k norms' outputs: contiguous heads.
        query_TND = torch.randn(num_tokens, dims["N"], head_dim, **kw)
        key_TKD = torch.randn(num_tokens, dims["K"], head_dim, **kw)
        if positions_kind == "text":
            positions = packed_positions(num_tokens)
        else:
            positions = mrope_positions(num_tokens)
        tangents = [
            torch.randn(num_tokens, dims["N"], head_dim, **kw),
            torch.randn(num_tokens, dims["K"], head_dim, **kw),
        ]
        primals = [
            query_TND.requires_grad_(True),
            key_TKD.requires_grad_(True),
            positions,
            cos_sin_cache(dims["R"]),
        ]
        return primals, tangents

    def scalars(self, case):
        return {"mrope_section": MROPE_SECTION}

    def unsupported_inputs(self, backend):
        dims = op.MODEL_DIMS["Qwen3.5 4B"]
        query_TND, key_TKD, positions_T, cache_PC = self.make_inputs(
            (64, dims, "text")
        )[0]
        positions_T4 = torch.zeros(64, 4, device="cuda", dtype=torch.int64)
        return [
            [query_TND, key_TKD, None, cache_PC],
            [query_TND, key_TKD, positions_T4, cache_PC],
            [query_TND, key_TKD, positions_T.int(), cache_PC],
            [query_TND.half(), key_TKD.half(), positions_T, cache_PC],
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, dims, "text"))[0],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Heads spanning 2^31 elements overflow the
        # int32 specializations' indexing, a guard they check, so the int64
        # ones run.
        kw = dict(device="meta", dtype=torch.bfloat16)
        num_tokens = 2**20
        query_TND = torch.empty(num_tokens, 16, 256, **kw)
        cache_PC = torch.empty(4096, 128, device="meta")
        for num_kv_heads, positions_shape, name in [
            (4, (num_tokens,), "bf16_text_int64_indexing"),
            (1, (num_tokens,), "bf16_text_one_kv_head_int64_indexing"),
            (4, (num_tokens, 3), "bf16_multimodal_int64_indexing"),
            (1, (num_tokens, 3), "bf16_multimodal_one_kv_head_int64_indexing"),
        ]:
            key_TKD = torch.empty(num_tokens, num_kv_heads, 256, **kw)
            positions = torch.empty(positions_shape, device="meta", dtype=torch.int64)
            primals = [query_TND, key_TKD, positions, cache_PC]
            self.assertEqual(
                REGION.specialization(primals, mrope_section=MROPE_SECTION), name
            )

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.qwen3_5.flavors import build_model_config
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        # The debug flavor's full attention with the production rotary width
        # and mrope_section; the method reads only those and the RoPE cache.
        config = next(
            layer.attention
            for layer in build_model_config(
                "debugmodel", parallelism=ParallelismConfig()
            ).layers
            if isinstance(layer.attention, Qwen35Attention.Config)
        )
        method = inspect.unwrap(Qwen35Attention._partial_rope)
        modules = {}

        def reference(query_TND, key_TKD, positions, cache_PC, *, mrope_section):
            rotary_dim = cache_PC.shape[-1] // 2
            key = (rotary_dim, tuple(mrope_section))
            if key not in modules:
                rope = dataclasses.replace(
                    config.rope,
                    dim=rotary_dim,
                    max_context_length=MAX_CONTEXT_LENGTH,
                    mrope_section=list(mrope_section),
                )
                with torch.device("cuda"):
                    modules[key] = dataclasses.replace(
                        config, rotary_dim=rotary_dim, rope=rope
                    ).build()
            attention = modules[key]
            attention.rope.cache = cache_PC
            return method(attention, query_TND, key_TKD, positions)

        return reference


if __name__ == "__main__":
    unittest.main()
