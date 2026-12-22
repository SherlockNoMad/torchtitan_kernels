# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.gdn_split_in_proj``."""

import inspect
import unittest

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import gdn_split_in_proj as op
from torchtitan_kernels.kernels.inductor_triton.gdn_split_in_proj import REGION
from torchtitan_kernels.kernels.triton import gdn_split_in_proj as triton_op
from torchtitan_kernels.kernels.triton.gdn_split_in_proj import kernels

# (num_tokens, dims): every model's dims at a few token counts, then key head
# counts no model uses.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)] + [
    (7, {"G": 2, "H": 8, "K": 128, "V": 128}),
    (5, {"G": 3, "H": 3, "K": 128, "V": 128}),
]


def _split_sizes(dims):
    """``GDN.Config.in_proj_split_sizes``: one key head's q, k, v, z, a, b."""
    heads_per_key = dims["H"] // dims["G"]
    value_dim = heads_per_key * dims["V"]
    return [dims["K"], dims["K"], value_dim, value_dim, heads_per_key, heads_per_key]


class TestGdnSplitInProj(OpContract, unittest.TestCase):
    OP = staticmethod(op.gdn_split_in_proj)
    NATIVE = staticmethod(op.native_gdn_split_in_proj)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        split_sizes = _split_sizes(dims)
        num_channels = dims["G"] * sum(split_sizes)
        qkv_channels = 2 * dims["G"] * dims["K"] + dims["H"] * dims["V"]
        projected_TC = torch.randn(num_tokens, num_channels, **kw).requires_grad_(True)
        tangents = [
            torch.randn(num_tokens, qkv_channels, **kw),
            torch.randn(num_tokens, dims["H"], **kw),
            torch.randn(num_tokens, dims["H"], **kw),
            torch.randn(num_tokens, dims["H"], dims["V"], **kw),
        ]
        return [projected_TC, split_sizes, dims["V"]], tangents

    def torchtitan_reference(self):
        from torchtitan.models.common.attention.gdn import _split_in_proj_with_grad

        return inspect.unwrap(_split_in_proj_with_grad)

    def unsupported_inputs(self, backend):
        dims = {"G": 4, "H": 8, "K": 128, "V": 128}
        projected_TC, split_sizes, value_head_dim = self.make_inputs((64, dims))[0]
        if backend == "triton":
            return [
                [projected_TC.double(), split_sizes, value_head_dim],
                [projected_TC.detach().cpu(), split_sizes, value_head_dim],
                [projected_TC[None], split_sizes, value_head_dim],
                # Channels that aren't whole key heads.
                [projected_TC[:, 1:], split_sizes, value_head_dim],
                [projected_TC, split_sizes[:5], value_head_dim],
                # An empty section (the same channels per key head).
                [projected_TC, [*split_sizes[:4], 0, 4], value_head_dim],
                # A value head dim that doesn't divide the z channels.
                [projected_TC, split_sizes, 384],
            ]
        return [
            [projected_TC.half(), split_sizes, value_head_dim],
            # Three of the four key heads: a row stride other than C.
            [projected_TC[:, : 3 * sum(split_sizes)], split_sizes, value_head_dim],
            # 5 value heads per key head: no model's split_sizes.
            self.make_inputs((64, {"G": 2, "H": 10, "K": 128, "V": 128}))[0],
            # Inductor compiles each symbolic size as >= 2.
            [projected_TC[:1], split_sizes, value_head_dim],
        ]

    def _assert_triton_matches_native(self, primals, tangents):
        primals = [
            p.detach().requires_grad_(True) if isinstance(p, torch.Tensor) else p
            for p in primals
        ]
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(self.NATIVE, primals, tangents),
        )

    def test_triton_any_tokens_sizes_and_dtypes(self):
        # Token counts that leave a partial block (1 included), sections of
        # other widths (q and k, a and b of different widths, none a power of
        # two), and fp16 and fp32.
        model_dims = {repr(d): d for d in op.MODEL_DIMS.values()}.values()
        for dims in model_dims:
            for num_tokens in (1, 3, 33, 1029):
                with self.subTest(dims=dims, num_tokens=num_tokens):
                    self._assert_triton_matches_native(
                        *self.make_inputs((num_tokens, dims))
                    )
        kw = {"device": "cuda"}
        for split_sizes, num_key_heads, value_head_dim, dtype in [
            ([64, 32, 96, 80, 5, 7], 3, 16, torch.bfloat16),
            ([128, 128, 384, 384, 3, 3], 4, 128, torch.float16),
            ([128, 128, 256, 256, 2, 2], 8, 128, torch.float32),
            ([1, 2, 3, 4, 5, 6], 5, 2, torch.float32),
        ]:
            for num_tokens in (1, 67):
                with self.subTest(split_sizes=split_sizes, dtype=dtype, t=num_tokens):
                    torch.manual_seed(0)
                    q, k, v, z, a, b = (num_key_heads * s for s in split_sizes)
                    projected_TC = torch.randn(
                        num_tokens, num_key_heads * sum(split_sizes), dtype=dtype, **kw
                    )
                    tangents = [
                        torch.randn(num_tokens, w, dtype=dtype, **kw)
                        for w in (q + k + v, a, b)
                    ] + [
                        torch.randn(
                            num_tokens,
                            z // value_head_dim,
                            value_head_dim,
                            dtype=dtype,
                            **kw,
                        )
                    ]
                    self._assert_triton_matches_native(
                        [projected_TC, split_sizes, value_head_dim], tangents
                    )

    def test_triton_copies_every_bit_pattern(self):
        # Random bits (NaN payloads, signed zeros, subnormals) come through
        # unchanged, both ways.
        dims = op.MODEL_DIMS["Qwen3.6 35B-A3B (TP2)"]
        primals, tangents = self.make_inputs((257, dims))

        def bits(t):
            return torch.randint_like(t, -(2**15), 2**15, dtype=torch.int16).view(
                t.dtype
            )

        primals[0] = bits(primals[0])
        self._assert_triton_matches_native(primals, [bits(t) for t in tangents])

    def test_triton_strided_inputs_and_tangents(self):
        # projected_TC as the last C columns of wider rows, one element off a
        # 16-byte boundary, or transposed (copied first); output gradients
        # strided, transposed or expanded.
        dims = op.MODEL_DIMS["Qwen3.6 35B-A3B (TP2)"]
        (projected_TC, split_sizes, value_head_dim), tangents = self.make_inputs(
            (129, dims)
        )
        x = projected_TC.detach()
        num_tokens, num_channels = x.shape
        wide = torch.zeros(num_tokens, num_channels + 9, **self._like(x))
        wide[:, 9:] = x
        shifted = torch.zeros(num_tokens * num_channels + 1, **self._like(x))
        shifted = shifted[1:].view(num_tokens, num_channels)
        shifted.copy_(x)
        transposed = x.t().contiguous().t()
        grad_qkv, grad_a, grad_b, grad_gate = tangents
        wide_grad_qkv = torch.zeros(num_tokens, grad_qkv.shape[1] + 3, **self._like(x))
        wide_grad_qkv[:, 3:] = grad_qkv
        strided = [
            wide_grad_qkv[:, 3:],
            grad_a[:1].expand_as(grad_a),
            grad_b.t().contiguous().t(),
            grad_gate.transpose(1, 2).contiguous().transpose(1, 2),
        ]
        for name, inputs, grads in [
            ("wider rows", wide[:, 9:], tangents),
            ("misaligned", shifted, tangents),
            ("transposed", transposed, tangents),
            ("strided tangents", x, strided),
        ]:
            with self.subTest(name=name):
                self._assert_triton_matches_native(
                    [inputs, split_sizes, value_head_dim], grads
                )

    @staticmethod
    def _like(x):
        return {"dtype": x.dtype, "device": x.device}

    def test_triton_reads_in_place(self):
        # Every model's projected_TC, and the last C columns of wider rows,
        # are read without a copy.
        for model, dims in op.MODEL_DIMS.items():
            projected_TC = self.make_inputs((64, dims))[0][0]
            num_channels = projected_TC.shape[1]
            wide = torch.cat([projected_TC] * 2, dim=1)
            for x in (projected_TC, wide[:, 3 : 3 + num_channels]):
                with self.subTest(model=model, stride=x.stride()):
                    rows = kernels._rows(x, num_channels)
                    self.assertEqual(rows.data_ptr(), x.data_ptr())

    def test_triton_saves_nothing(self):
        # The backward copies the output gradients back: neither projected_TC
        # nor an output stays alive for it.
        primals, _ = self.make_inputs((64, op.MODEL_DIMS["Qwen3.6 35B-A3B (TP2)"]))
        outputs = op.gdn_split_in_proj(*primals, backend="triton")
        self.assertEqual(outputs[0].grad_fn.saved_tensors, ())

    def test_triton_opcheck(self):
        for case in [(64, op.MODEL_DIMS["Qwen3.5 27B"]), (1, self.CASES[-1][1])]:
            with self.subTest(case=case):
                (projected_TC, split_sizes, value_head_dim), tangents = (
                    self.make_inputs(case)
                )
                kw = {"split_sizes": split_sizes, "value_head_dim": value_head_dim}
                for fn, args in [
                    (triton_op._OP.forward_op, ([projected_TC.detach()],)),
                    (triton_op._OP.backward_op, ([], [], tangents)),
                ]:
                    torch.library.opcheck(
                        fn, args, kw, test_utils=("test_schema", "test_faketensor")
                    )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. The specializations index with int64, so
        # 2^31 elements of projected_TC and more run the same ones, up to 1M
        # tokens. Each model's key heads run the ones that pin them; a TP
        # shard no model has (2 key heads) runs the symbolic ones.
        model_heads = {(d["G"], d["H"] // d["G"]) for d in op.MODEL_DIMS.values()}
        for num_tokens, num_key_heads, heads_per_key in [
            (2**17, 16, 2),
            (2**18, 16, 2),
            (2**12, 4, 3),
            (2**12, 2, 4),
            (2**20, 2, 8),
        ] + [(2**20, g, r) for g, r in sorted(model_heads)]:
            with self.subTest(num_tokens=num_tokens, num_key_heads=num_key_heads):
                dims = {"G": num_key_heads, "H": num_key_heads * heads_per_key}
                split_sizes = _split_sizes(dict(dims, K=128, V=128))
                projected_TC = torch.empty(
                    num_tokens,
                    num_key_heads * sum(split_sizes),
                    device="meta",
                    dtype=torch.bfloat16,
                )
                name = f"bf16_{heads_per_key}_heads_per_key"
                if (num_key_heads, heads_per_key) not in model_heads:
                    name += "_tp"
                elif num_key_heads != 16:
                    name += f"_tp{16 // num_key_heads}"
                self.assertEqual(
                    REGION.specialization([projected_TC, split_sizes, 128]), name
                )

    def test_native_matches_torchtitan_no_grad(self):
        # The generator's no-grad split: the same function, compiled separately.
        if not HAS_TORCHTITAN:
            self.skipTest("torchtitan is not installed")
        from torchtitan.models.common.attention.gdn import _split_in_proj_no_grad

        reference = inspect.unwrap(_split_in_proj_no_grad)
        for case in self.CASES:
            with self.subTest(case=case), torch.no_grad():
                primals, _ = self.make_inputs(case)
                self.assert_bitwise(self.NATIVE(*primals), reference(*primals))


if __name__ == "__main__":
    unittest.main()
