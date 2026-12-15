# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.qwen3_8_flash_next_partial_rope``."""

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
from torchtitan_kernels.interfaces import qwen3_8_flash_next_partial_rope as op

MROPE_SECTION = (11, 11, 10)

# (num_tokens, dims, positions): every model's dims at a few token counts,
# with text ([T]) and multimodal ([T, 3]) positions.
CASES = [
    (t, dims, positions)
    for dims in op.MODEL_DIMS.values()
    for t in (256, 129, 2)
    for positions in ("text", "multimodal")
]


class TestQwen38FlashNextPartialRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.qwen3_8_flash_next_partial_rope)
    NATIVE = staticmethod(op.native_qwen3_8_flash_next_partial_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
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

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.qwen3_8_flash_next.attention import QSAAttention
        from torchtitan.models.qwen3_8_flash_next.flavors import build_model_config

        # The debug flavor's QSA attention with the production rotary width and
        # mrope_section; the method reads only those and the RoPE cache.
        config = next(
            layer.attention
            for layer in build_model_config(
                "debugmodel", parallelism=ParallelismConfig()
            ).layers
            if isinstance(layer.attention, QSAAttention.Config)
        )
        method = inspect.unwrap(QSAAttention._partial_rope)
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
