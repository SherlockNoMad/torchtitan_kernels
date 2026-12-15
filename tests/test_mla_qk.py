# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mla_qk``."""

import inspect
import unittest

import torch

from contract import OpContract
from rope_inputs import complex_cache, packed_positions
from torchtitan_kernels.interfaces import mla_qk as op

# (num_tokens, dims, with positions): every model's dims at a few token
# counts, then calls without positions (token t at position t).
CASES = [(t, dims, True) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)] + [
    (t, op.MODEL_DIMS["DeepSeek-V3 16B"], False) for t in (256, 129)
]

# wkv_a's output is [T, kv_lora_rank + R]; k_pe is its last R columns.
_KV_LORA_RANK = 512


class TestMLAQK(OpContract, unittest.TestCase):
    OP = staticmethod(op.mla_qk)
    NATIVE = staticmethod(op.native_mla_qk)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, True)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, with_positions = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_heads, rope_dim = dims["H"], dims["R"]
        head_dim = dims["N"] + rope_dim
        q_THK = torch.randn(num_tokens, num_heads, head_dim, **kw).requires_grad_(True)
        k_pe_TR = torch.randn(num_tokens, _KV_LORA_RANK + rope_dim, **kw)[
            :, _KV_LORA_RANK:
        ].requires_grad_(True)
        positions_T = packed_positions(num_tokens) if with_positions else None
        tangents = [
            torch.randn(num_tokens, num_heads, head_dim, **kw),
            torch.randn(num_tokens, 1, rope_dim, **kw),
        ]
        return [q_THK, k_pe_TR, positions_T, complex_cache(rope_dim)], tangents

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention
        from torchtitan.models.deepseek_v3.flavors import build_model_config

        # The debug flavor's MLA has the production head dims (N 128, R 64);
        # the method reads only those and the RoPE cache.
        config = (
            build_model_config("debugmodel", parallelism=ParallelismConfig())
            .layers[0]
            .attention
        )
        self.assertEqual((config.qk_nope_head_dim, config.qk_rope_head_dim), (128, 64))
        with torch.device("cuda"):
            attention = config.build()
        method = inspect.unwrap(DeepSeekMLAAttention._apply_rope_to_q_and_k_pe)

        def reference(q_THK, k_pe_TR, positions_T, cache_PF):
            attention.rope.cache = cache_PF
            return method(attention, q_THK, k_pe_TR, positions_T)

        return reference


if __name__ == "__main__":
    unittest.main()
