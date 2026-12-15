# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.cos_sin_rope``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from rope_inputs import cos_sin_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import cos_sin_rope as op

# (num_tokens, model, dims, with positions): every model's dims at a few token
# counts, then calls without positions (token t at position t).
CASES = [
    (t, name, dims, True) for name, dims in op.MODEL_DIMS.items() for t in (256, 129, 2)
] + [(t, "Qwen3 8B", op.MODEL_DIMS["Qwen3 8B"], False) for t in (256, 129)]

# Qwen3.5's attention heads are 256 wide; partial_rope rotates the first 64.
_HEAD_DIM = {"Qwen3.5": 256, "Qwen3.6": 256, "Qwen3.8": 256}
_MROPE_SECTION = [11, 11, 10]


def _head_dim(name: str, rotary_dim: int) -> int:
    return _HEAD_DIM.get(name.split()[0], rotary_dim)


def _reference(rope_cls, **config):
    forward = inspect.unwrap(rope_cls.forward)

    def reference(query_TNR, key_TKR, positions_T, cache_PC, *, inverse=False):
        rope = rope_cls.Config(
            dim=query_TNR.shape[-1], max_context_length=MAX_CONTEXT_LENGTH, **config
        ).build()
        rope.cache = cache_PC
        return forward(rope, query_TNR, key_TKR, positions_T, inverse=inverse)

    return reference


class TestCosSinRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.cos_sin_rope)
    NATIVE = staticmethod(op.native_cos_sin_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, dims, True)

    def make_inputs(self, case, seed=0):
        num_tokens, name, dims, with_positions = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        rotary_dim = dims["R"]
        head_dim = _head_dim(name, rotary_dim)
        query_TNR = torch.randn(num_tokens, dims["N"], head_dim, **kw)[
            ..., :rotary_dim
        ].requires_grad_(True)
        key_TKR = torch.randn(num_tokens, dims["K"], head_dim, **kw)[
            ..., :rotary_dim
        ].requires_grad_(True)
        positions_T = packed_positions(num_tokens) if with_positions else None
        tangents = [
            torch.randn(num_tokens, dims["N"], rotary_dim, **kw),
            torch.randn(num_tokens, dims["K"], rotary_dim, **kw),
        ]
        return [query_TNR, key_TKR, positions_T, cos_sin_cache(rotary_dim)], tangents

    def torchtitan_reference(self):
        from torchtitan.models.common.rope import CosSinRoPE

        return _reference(CosSinRoPE)

    def test_native_matches_mrope_with_text_positions(self):
        # A second torchtitan function: Qwen3.5's MRoPE.forward is
        # CosSinRoPE.forward, and [T] positions take CosSinRoPE's cache lookup.
        from torchtitan.models.qwen3_5.rope import MRoPE

        reference = _reference(MRoPE, mrope_section=_MROPE_SECTION)
        for case in CASES:
            if case[1].split()[0] not in _HEAD_DIM:
                continue
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                self.assert_bitwise(
                    forward_backward(op.native_cos_sin_rope, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )


if __name__ == "__main__":
    unittest.main()
