# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.mla_kv``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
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

    def slice_tokens(self, tensors, k):
        # Copies with the same strides and storage offset: a k-token batch of
        # Kimi K3 also passes k_shared_TR as the last R columns of wider rows,
        # which a dense copy loses.
        copies = []
        for t in tensors:
            if isinstance(t, torch.Tensor):
                t = t[:k]
                end = sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
                buffer = t.new_empty(t.storage_offset() + end)
                t = buffer.as_strided(t.shape, t.stride(), t.storage_offset()).copy_(t)
            copies.append(t)
        return copies

    def make_inputs(self, case, seed=0):
        num_tokens, name, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        num_heads, nope_dim, rope_dim, value_dim = (dims[d] for d in "HNRV")
        layout = op.model_layout(name)
        # Only the query's width is read: it takes no gradient here.
        if layout == "ulysses_slice":
            # Ulysses CP: q and kv are the column slices of one packed tensor.
            q_THK, kv_THP = torch.split(
                torch.randn(
                    num_tokens, num_heads, 2 * nope_dim + rope_dim + value_dim, **kw
                ),
                [nope_dim + rope_dim, nope_dim + value_dim],
                dim=-1,
            )
            kv_THP = kv_THP.detach().requires_grad_(True)
        else:
            q_THK = torch.randn(num_tokens, num_heads, nope_dim + rope_dim, **kw)
            kv_THP = torch.randn(
                num_tokens, num_heads, nope_dim + value_dim, **kw
            ).requires_grad_(True)
        if layout == "kv_lora_slice":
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
        # One case per layout: contiguous, kv_lora_slice, ulysses_slice.
        firsts = {}
        for case in self.CASES:
            firsts.setdefault(op.model_layout(case[1]), case)
        for case in firsts.values():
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
        # Shapes only: meta tensors. The specializations index with int64, so
        # a tensor of 2^31 elements or more runs the same one, up to 1M tokens
        # and beyond.
        kw = dict(device="meta", dtype=torch.bfloat16)
        for num_tokens, num_heads, layout in [
            (2**12, 128, "contiguous"),
            (2**16, 128, "contiguous"),
            (2**20, 16, "contiguous"),
            (2**12, 96, "kv_lora_slice"),
            (2**17, 96, "kv_lora_slice"),
            (2**14, 24, "ulysses_slice"),
            (2**20, 3, "ulysses_slice"),
            (2**22, 12, "ulysses_slice"),
        ]:
            if layout == "ulysses_slice":
                kv_THP = torch.empty(num_tokens, num_heads, 448, **kw)[..., 192:]
            else:
                kv_THP = torch.empty(num_tokens, num_heads, 256, **kw)
            if layout == "kv_lora_slice":
                k_shared_TR = torch.empty(num_tokens, 576, **kw)[:, 512:]
            else:
                k_shared_TR = torch.empty(num_tokens, 64, **kw)
            with self.subTest(num_tokens=num_tokens, layout=layout):
                self.assertEqual(
                    REGION.specialization([kv_THP, k_shared_TR, 128]),
                    f"bf16_{layout}_h{num_heads}",
                )

    def test_k_shared_grad_adds_heads_in_eager_order(self):
        # k_shared_TR's gradient sums the keys' rope part over the heads. With
        # random tangents, another order changes about 1 in 1e8 elements;
        # here each element's heads hold +2^24 and -2^24 in equal numbers and
        # +-1 otherwise, shuffled, so the order decides which +-1 terms an fp32
        # sum near 2^24 absorbs, and most elements differ if it changes.
        for name, dims in op.MODEL_DIMS.items():
            with self.subTest(model=name):
                primals, (tangent_k, tangent_v) = self.make_inputs((17, name, dims))
                num_tokens, num_heads, width = tangent_k.shape
                rope_dim = dims["R"]
                g = torch.Generator(device="cuda").manual_seed(0)
                kw = dict(device="cuda", generator=g)
                quarter = num_heads // 4
                values_TRH = torch.randint(
                    0, 2, (num_tokens, rope_dim, num_heads), **kw
                )
                values_TRH = values_TRH.float() * 2 - 1
                values_TRH[..., :quarter] = 2.0**24
                values_TRH[..., quarter : 2 * quarter] = -(2.0**24)
                order_TRH = torch.rand(values_TRH.shape, **kw).argsort(-1)
                values_TRH = values_TRH.gather(-1, order_TRH)
                tangent_k[..., width - rope_dim :] = values_TRH.transpose(1, 2)
                tangents = [tangent_k, tangent_v]
                got = forward_backward(
                    op.mla_kv, primals, tangents, backend="inductor_triton"
                )
                self.assert_bitwise(
                    got, forward_backward(self.NATIVE, primals, tangents)
                )

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.mla import materialize_mla_kv

        return inspect.unwrap(materialize_mla_kv)


if __name__ == "__main__":
    unittest.main()
