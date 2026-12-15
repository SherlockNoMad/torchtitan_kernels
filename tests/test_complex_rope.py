# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.complex_rope``."""

import inspect
import unittest

import torch

from contract import OpContract
from rope_inputs import complex_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import complex_rope as op

# (num_tokens, call site, dims, with positions): every model's dims at a few
# token counts, then calls without positions (token t at position t).
CASES = [
    (t, name, dims, True) for name, dims in op.MODEL_DIMS.items() for t in (256, 129, 2)
] + [(t, "Llama 3 8B", op.MODEL_DIMS["Llama 3 8B"], False) for t in (256, 129)]


def _call_site(name: str, rotary_dim: int) -> tuple[int, int | None, bool]:
    """``(query row width, key row width, inverse)`` at ``name``'s call site.

    MLA callers rotate the last R columns of wider rows, and pass those views.
    """
    if name.startswith(("DeepSeek-V3", "Kimi K2.7")):
        return 192, 576, False  # q [T, N, 128 + 64], wkv_a's [T, 512 + 64]
    if name.endswith("attention output"):
        return 512, None, True
    if name.endswith("attention"):
        return 512, 512, False
    if name.endswith("indexer"):
        return 128, None, False
    if name.endswith("compressor"):
        return 512, None, False
    return rotary_dim, rotary_dim, False


class TestComplexRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.complex_rope)
    NATIVE = staticmethod(op.native_complex_rope)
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
        query_width, key_width, _ = _call_site(name, rotary_dim)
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
        return {"inverse": _call_site(name, dims["R"])[2]}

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


if __name__ == "__main__":
    unittest.main()
