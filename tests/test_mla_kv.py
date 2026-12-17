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
from torchtitan_kernels.kernels.inductor_triton.mla_kv import REGION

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

    # REGION stays unset: it takes (kv_THP, k_shared_TR, nope_head_dim), not
    # the op's arguments (the interface reads q's width). The checks the
    # contract runs on it are here.
    def test_region_opcheck(self):
        for case in (self.CASES[0], self.CASES[-3]):  # both k_shared layouts
            with self.subTest(case=case):
                (q_THK, kv_THP, k_shared_TR), tangents = self.make_inputs(case)
                nope_head_dim = q_THK.shape[-1] - k_shared_TR.shape[-1]
                spec = REGION.specialization([kv_THP, k_shared_TR, nope_head_dim])
                tensors = [kv_THP.detach(), k_shared_TR.detach()]
                outputs = REGION.forward_op(spec, tensors)
                for fn, fn_args in [
                    (REGION.forward_op, (spec, tensors)),
                    (REGION.backward_op, (spec, tensors, outputs, tangents)),
                ]:
                    torch.library.opcheck(
                        fn, fn_args, test_utils=("test_schema", "test_faketensor")
                    )

    def test_values_are_a_view(self):
        # The values alias kv_THP as native's do, eager and under torch.compile
        # (whose outputs share kv_THP's storage without being autograd views).
        primals, _ = self.make_inputs(self.CASES[0])
        for wrap in (lambda fn: fn, torch.compile):
            with self.subTest(compiled=wrap is torch.compile):
                _, want_THV = wrap(op.native_mla_kv)(*primals)
                _, v_THV = wrap(op.mla_kv)(*primals, backend="inductor_triton")
                self.assertEqual(
                    (v_THV._is_view(), v_THV.data_ptr(), v_THV.stride()),
                    (want_THV._is_view(), want_THV.data_ptr(), want_THV.stride()),
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. A tensor of 2^31 elements or more runs
        # the int64-indexed specialization, up to 1M tokens and beyond.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for num_tokens, num_heads, suffix in [
            (2**12, 128, ""),
            (2**16, 128, "_int64_indexing"),
            (2**20, 16, "_int64_indexing"),
        ]:
            kv_THP = torch.empty(num_tokens, num_heads, 256, **kw)
            for k_shared_TR, layout in [
                (torch.empty(num_tokens, 64, **kw), "contiguous"),
                (torch.empty(num_tokens, 576, **kw)[:, 512:], "kv_lora_slice"),
            ]:
                with self.subTest(num_tokens=num_tokens, layout=layout):
                    self.assertEqual(
                        REGION.specialization([kv_THP, k_shared_TR, 128]),
                        f"bf16_{layout}{suffix}",
                    )

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.mla import materialize_mla_kv

        return inspect.unwrap(materialize_mla_kv)


if __name__ == "__main__":
    unittest.main()
