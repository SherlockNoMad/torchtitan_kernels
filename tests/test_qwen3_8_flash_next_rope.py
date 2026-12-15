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

MROPE_SECTION = (11, 11, 10)

# (num_tokens, call site, dims, positions): every model's dims at a few token
# counts, with text ([T]) and multimodal ([T, 3]) positions.
CASES = [
    (t, name, dims, positions)
    for name, dims in op.MODEL_DIMS.items()
    for t in (256, 129, 2)
    for positions in ("text", "multimodal")
]


def _head_dim(name: str) -> int:
    """Each caller rotates the first R channels of its heads (normed, contiguous)."""
    return 256 if name.endswith("attention") else 128


class TestQwen38FlashNextRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.qwen3_8_flash_next_rope)
    NATIVE = staticmethod(op.native_qwen3_8_flash_next_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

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
