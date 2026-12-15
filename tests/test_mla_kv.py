# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mla_kv``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import mla_kv as op

# (num_tokens, model, dims): every model's dims at a few token counts.
CASES = [(t, name, dims) for name, dims in op.MODEL_DIMS.items() for t in (256, 129, 2)]

# Kimi K3 passes the shared key as the last R columns of wkv_a's
# [T, kv_lora_rank + R] output; DeepSeek-V3 MLA passes mla_qk's rotated key.
_KV_LORA_RANK = 512


class TestMLAKV(OpContract, unittest.TestCase):
    OP = staticmethod(op.mla_kv)
    NATIVE = staticmethod(op.native_mla_kv)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model, dims)

    def make_inputs(self, case, seed=0):
        num_tokens, name, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_heads, nope_dim, rope_dim, value_dim = (dims[d] for d in "HNRV")
        # Only the query's width is read: it takes no gradient here.
        q_THK = torch.randn(num_tokens, num_heads, nope_dim + rope_dim, **kw)
        kv_THP = torch.randn(
            num_tokens, num_heads, nope_dim + value_dim, **kw
        ).requires_grad_(True)
        if name.startswith("Kimi K3"):
            k_shared_TR = torch.randn(num_tokens, _KV_LORA_RANK + rope_dim, **kw)[
                :, _KV_LORA_RANK:
            ]
        else:
            k_shared_TR = torch.randn(num_tokens, rope_dim, **kw)
        k_shared_TR.requires_grad_(True)
        tangents = [
            torch.randn(num_tokens, num_heads, nope_dim + rope_dim, **kw),
            torch.randn(num_tokens, num_heads, value_dim, **kw),
        ]
        return [q_THK, kv_THP, k_shared_TR], tangents

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.mla import materialize_mla_kv

        return inspect.unwrap(materialize_mla_kv)


if __name__ == "__main__":
    unittest.main()
