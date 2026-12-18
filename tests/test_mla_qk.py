# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mla_qk``."""

import inspect
import unittest

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from rope_inputs import complex_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import mla_qk as op
from torchtitan_kernels.kernels.inductor_triton.mla_qk import recipe, REGION

# (num_tokens, dims, with positions): every model's dims at a few token
# counts, with positions, as torchtitan's models call the op.
CASES = [(t, dims, True) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]
# Calls without positions (token t at position t), which only native supports.
NO_POSITION_CASES = [(t, op.MODEL_DIMS["DeepSeek-V3 16B"], False) for t in (256, 129)]

_KV_LORA_RANK = recipe.KV_LORA_RANK


class TestMLAQK(OpContract, unittest.TestCase):
    OP = staticmethod(op.mla_qk)
    NATIVE = staticmethod(op.native_mla_qk)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # Widths no model uses (generate checks it bitwise with native there).
    UNRUN_KERNELS = ("bf16",)
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def slice_tokens(self, tensors, k):
        # Copies with the same strides and storage offset: a k-token batch's
        # rope key is also the last R columns of wkv_a's output, which a dense
        # copy loses.
        copies = []
        for t in tensors:
            if isinstance(t, torch.Tensor):
                t = t[:k]
                end = sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
                buffer = t.new_empty(t.storage_offset() + end)
                t = buffer.as_strided(t.shape, t.stride(), t.storage_offset()).copy_(t)
            copies.append(t)
        return copies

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

    def unsupported_inputs(self, backend):
        case = (64, op.MODEL_DIMS["DeepSeek-V3 16B"], True)
        q_THK, k_pe_TR, positions_T, cache_PF = self.make_inputs(case)[0]
        return [
            [q_THK, k_pe_TR, None, cache_PF],
            [q_THK, k_pe_TR, positions_T.int(), cache_PF],
            [q_THK.half(), k_pe_TR.half(), positions_T, cache_PF],
            [q_THK, k_pe_TR.contiguous(), positions_T, cache_PF],
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, *case[1:]))[0],
        ]

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_native_matches_torchtitan_without_positions(self):
        reference = self.torchtitan_reference()
        for case in NO_POSITION_CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                self.assert_bitwise(
                    forward_backward(op.native_mla_qk, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens, queries spanning 2^31
        # elements overflow the int32 specialization's indexing, a guard it
        # checks, so the int64 one runs.
        num_tokens = 2**20
        kw = dict(device="meta", dtype=torch.bfloat16)
        for dims in op.MODEL_DIMS.values():
            rope_dim = dims["R"]
            primals = [
                torch.empty(num_tokens, dims["H"], dims["N"] + rope_dim, **kw),
                torch.empty(num_tokens, _KV_LORA_RANK + rope_dim, **kw)[
                    :, _KV_LORA_RANK:
                ],
                torch.empty(num_tokens, device="meta", dtype=torch.int64),
                torch.empty(
                    MAX_CONTEXT_LENGTH,
                    rope_dim // 2,
                    device="meta",
                    dtype=torch.complex64,
                ),
            ]
            with self.subTest(dims=dims):
                self.assertEqual(
                    REGION.specialization(primals), "bf16_n128_r64_int64_indexing"
                )


if __name__ == "__main__":
    unittest.main()
