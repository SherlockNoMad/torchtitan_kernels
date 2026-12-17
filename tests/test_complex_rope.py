# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.complex_rope``."""

import inspect
import unittest

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from rope_inputs import complex_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import complex_rope as op
from torchtitan_kernels.kernels.inductor_triton.complex_rope import recipe, REGION

# (num_tokens, call site, dims, with positions): every model's dims at a few
# token counts, with positions, as torchtitan's models call the op.
CASES = [
    (t, name, dims, True) for name, dims in op.MODEL_DIMS.items() for t in (256, 129, 2)
]
# Calls without positions (token t at position t), which only native supports.
NO_POSITION_CASES = [
    (t, "Llama 3 8B", op.MODEL_DIMS["Llama 3 8B"], False) for t in (256, 129)
]


class TestComplexRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.complex_rope)
    NATIVE = staticmethod(op.native_complex_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def slice_tokens(self, tensors, k):
        # Copies with the same strides and storage offset: a k-token batch's
        # query and key are also the last R columns of wider rows, which a
        # dense copy loses.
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
        return (num_tokens, model, dims, True)

    def make_inputs(self, case, seed=0):
        num_tokens, name, dims, with_positions = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        rotary_dim = dims["R"]
        query_width, key_width, _ = recipe.call_site(name, rotary_dim)
        if "K" not in dims:
            key_width = None
        query_TNR = torch.randn(num_tokens, dims["N"], query_width, **kw)[
            ..., -rotary_dim:
        ].requires_grad_(True)
        key_TKR = None
        tangents = [torch.randn(num_tokens, dims["N"], rotary_dim, **kw)]
        if key_width is not None:
            key_TKR = torch.randn(num_tokens, dims["K"], key_width, **kw)[
                ..., -rotary_dim:
            ].requires_grad_(True)
            tangents.append(torch.randn(num_tokens, dims["K"], rotary_dim, **kw))
        positions_T = packed_positions(num_tokens) if with_positions else None
        return [query_TNR, key_TKR, positions_T, complex_cache(rotary_dim)], tangents

    def scalars(self, case):
        _, name, dims, _ = case
        return {"inverse": recipe.call_site(name, dims["R"])[2]}

    def torchtitan_reference(self):
        from torchtitan.models.common.rope import ComplexRoPE

        forward = inspect.unwrap(ComplexRoPE.forward)

        def reference(query_TNR, key_TKR, positions_T, cache_PF, *, inverse=False):
            rope = ComplexRoPE.Config(
                dim=query_TNR.shape[-1], max_context_length=MAX_CONTEXT_LENGTH
            ).build()
            rope.cache = cache_PF
            return forward(rope, query_TNR, key_TKR, positions_T, inverse=inverse)

        return reference

    def unsupported_inputs(self, backend):
        case = (64, "Llama 3 8B", op.MODEL_DIMS["Llama 3 8B"], True)
        query_TNR, key_TKR, positions_T, cache_PF = self.make_inputs(case)[0]
        return [
            [query_TNR, key_TKR, None, cache_PF],
            [query_TNR, key_TKR, positions_T.int(), cache_PF],
            [query_TNR.half(), key_TKR.half(), positions_T, cache_PF],
            [query_TNR, key_TKR, positions_T, cache_PF.to(torch.complex128)],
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
                    forward_backward(op.native_complex_rope, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens, query rows spanning 2^31
        # elements overflow the int32 specializations' indexing, a guard they
        # check, so the int64 ones run.
        num_tokens = 2**20
        for model, name in [
            ("Llama 3 405B", "bf16_int64_indexing"),
            ("Muse Spark 816B-A42B", "bf16_int64_indexing"),
            ("DeepSeek-V3 671B", "bf16_rows_int64_indexing"),
            ("DeepSeek-V4 deepseek_v4_pro attention", "bf16_rows_int64_indexing"),
            ("DeepSeek-V4 deepseek_v4_pro indexer", "bf16_query_rows_int64_indexing"),
            (
                "DeepSeek-V4 deepseek_v4_pro attention output",
                "bf16_query_rows_inverse_int64_indexing",
            ),
            ("Llama 3 70B (TP8)", "bf16_one_kv_head"),
            ("DeepSeek-V4 deepseek_v4_pro compressor", "bf16_query_rows_one_head"),
        ]:
            dims = op.MODEL_DIMS[model]
            rotary_dim = dims["R"]
            query_width, key_width, inverse = recipe.call_site(model, rotary_dim)
            kw = dict(device="meta", dtype=torch.bfloat16)
            query_TNR = torch.empty(num_tokens, dims["N"], query_width, **kw)
            key_TKR = None
            if key_width is not None:
                key_TKR = torch.empty(num_tokens, dims["K"], key_width, **kw)
                key_TKR = key_TKR[..., -rotary_dim:]
            primals = [
                query_TNR[..., -rotary_dim:],
                key_TKR,
                torch.empty(num_tokens, device="meta", dtype=torch.int64),
                torch.empty(
                    MAX_CONTEXT_LENGTH,
                    rotary_dim // 2,
                    device="meta",
                    dtype=torch.complex64,
                ),
            ]
            with self.subTest(model=model):
                self.assertEqual(REGION.specialization(primals, inverse=inverse), name)


if __name__ == "__main__":
    unittest.main()
