# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.qwen3_8_flash_next_rope``."""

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
from torchtitan_kernels.interfaces import qwen3_8_flash_next_rope as op
from torchtitan_kernels.kernels.inductor_triton.qwen3_8_flash_next_rope import REGION

MROPE_SECTION = (11, 11, 10)

# (num_tokens, call site, dims, positions): every model's dims at a few token
# counts, with text ([T]) and multimodal ([T, 3]) positions. Then each call
# site at 32k tokens with text positions, the fewest the kernels compiled for
# many tokens take (the recipe's SPECIALIZATION_MIN_SIZES).
CASES = [
    (t, name, dims, positions)
    for name, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
    for positions in ("text", "multimodal")
] + [
    (2**15, name, dims, "text")
    for name, dims in op.MODEL_DIMS.items()
    if name.startswith("Qwen3.8 Flash Next ")
]


def _head_dim(name: str) -> int:
    """Each caller rotates the first R channels of its heads (normed, contiguous)."""
    return 256 if name.endswith("attention") else 128


class TestQwen38FlashNextRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.qwen3_8_flash_next_rope)
    NATIVE = staticmethod(op.native_qwen3_8_flash_next_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def slice_tokens(self, tensors, k):
        # Copies with the same strides: a k-token batch's query and key are
        # also the first R channels of wider heads, which a dense copy loses.
        return [
            torch.empty_strided(
                t[:k].shape, t.stride(), dtype=t.dtype, device=t.device
            ).copy_(t[:k])
            if isinstance(t, torch.Tensor)
            else t
            for t in tensors
        ]

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, dims, "text")

    def make_inputs(self, case, seed=0):
        num_tokens, name, dims, positions_kind = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        rotary_dim, head_dim = dims["R"], _head_dim(name)
        query_TNR = torch.randn(num_tokens, dims["N"], head_dim, **kw)[
            ..., :rotary_dim
        ].requires_grad_(True)
        key_TKR = None
        tangents = [torch.randn(num_tokens, dims["N"], rotary_dim, **kw)]
        if "K" in dims:
            key_TKR = torch.randn(num_tokens, dims["K"], head_dim, **kw)[
                ..., :rotary_dim
            ].requires_grad_(True)
            tangents.append(torch.randn(num_tokens, dims["K"], rotary_dim, **kw))
        if positions_kind == "text":
            positions = packed_positions(num_tokens)
        else:
            positions = mrope_positions(num_tokens)
        return [query_TNR, key_TKR, positions, cos_sin_cache(rotary_dim)], tangents

    def scalars(self, case):
        return {"mrope_section": MROPE_SECTION}

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens the attention's 256-wide
        # query heads span 2^31 elements, past the int32 specializations'
        # guards; the indexer's stay under 2^31.
        num_tokens = 2**20
        kw = dict(device="meta", dtype=torch.bfloat16)
        cache_PC = torch.empty(MAX_CONTEXT_LENGTH, 128, device="meta")
        for name, dims in op.MODEL_DIMS.items():
            width = 256 if name.endswith("attention") else 128
            query = torch.empty(num_tokens, dims["N"], width, **kw)[..., :64]
            key = None
            if "K" in dims:
                key = torch.empty(num_tokens, dims["K"], width, **kw)[..., :64]
            # "... attention", "... indexer query", "... indexer key".
            site = "_".join(name.split()[-2:]) if "indexer" in name else "attention"
            suffix = "_int64_indexing" if width == 256 else ""
            for shape, positions in [
                ((num_tokens,), "text"),
                ((num_tokens, 3), "multimodal"),
            ]:
                with self.subTest(model=name, positions=positions):
                    primals = [
                        query,
                        key,
                        torch.empty(shape, device="meta", dtype=torch.int64),
                        cache_PC,
                    ]
                    self.assertEqual(
                        REGION.specialization(primals, mrope_section=MROPE_SECTION),
                        f"bf16_{site}_{positions}{suffix}",
                    )

    def unsupported_inputs(self, backend):
        name = "Qwen4 35B-A3B attention"
        case = (64, name, op.MODEL_DIMS[name], "text")
        query_TNR, key_TKR, positions_T, cache_PC = self.make_inputs(case)[0]
        positions_T4 = torch.zeros(64, 4, device="cuda", dtype=torch.int64)
        return [
            [query_TNR, key_TKR, None, cache_PC],
            [query_TNR, key_TKR, positions_T4, cache_PC],
            [query_TNR, key_TKR, positions_T.int(), cache_PC],
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, *case[1:]))[0],
        ]

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_8_flash_next.attention import MRoPE

        forward = inspect.unwrap(MRoPE.forward)

        def reference(
            query_TNR, key_TKR, positions, cache_PC, *, inverse=False, mrope_section
        ):
            rope = MRoPE.Config(
                dim=query_TNR.shape[-1],
                max_context_length=MAX_CONTEXT_LENGTH,
                mrope_section=list(mrope_section),
            ).build()
            rope.cache = cache_PC
            return forward(rope, query_TNR, key_TKR, positions, inverse=inverse)

        return reference


if __name__ == "__main__":
    unittest.main()
