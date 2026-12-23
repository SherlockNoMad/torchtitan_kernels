# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.partial_rope``."""

import dataclasses
import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from rope_inputs import (
    cos_sin_cache,
    MAX_CONTEXT_LENGTH,
    mrope_positions,
    packed_positions,
)
from torchtitan_kernels.interfaces import partial_rope as op
from torchtitan_kernels.kernels.inductor_triton.partial_rope import REGION
from torchtitan_kernels.kernels.triton.partial_rope import kernels

MROPE_SECTION = (11, 11, 10)

# (num_tokens, dims, positions): every model's dims at a few token counts,
# with text ([T]) and multimodal ([T, 3]) positions.
CASES = [
    (t, dims, positions)
    for dims in op.MODEL_DIMS.values()
    for t in (256, 129, 2)
    for positions in ("text", "multimodal")
]


class TestPartialRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.partial_rope)
    NATIVE = staticmethod(op.native_partial_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, "text")

    def make_inputs(self, case, seed=0):
        num_tokens, dims, positions_kind = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        head_dim = dims["D"]
        # The q and k norms' outputs: contiguous heads.
        query_TND = torch.randn(num_tokens, dims["N"], head_dim, **kw)
        key_TKD = torch.randn(num_tokens, dims["K"], head_dim, **kw)
        if positions_kind == "text":
            positions = packed_positions(num_tokens)
        else:
            positions = mrope_positions(num_tokens)
        tangents = [
            torch.randn(num_tokens, dims["N"], head_dim, **kw),
            torch.randn(num_tokens, dims["K"], head_dim, **kw),
        ]
        primals = [
            query_TND.requires_grad_(True),
            key_TKD.requires_grad_(True),
            positions,
            cos_sin_cache(dims["R"]),
        ]
        return primals, tangents

    def scalars(self, case):
        return {"mrope_section": MROPE_SECTION}

    def unsupported_inputs(self, backend):
        dims = op.MODEL_DIMS["Qwen3.5 4B"]
        query_TND, key_TKD, positions_T, cache_PC = self.make_inputs(
            (64, dims, "text")
        )[0]
        positions_T4 = torch.zeros(64, 4, device="cuda", dtype=torch.int64)
        unsupported = [
            [query_TND, key_TKD, None, cache_PC],
            [query_TND, key_TKD, positions_T4, cache_PC],
            [query_TND, key_TKD, positions_T.int(), cache_PC],
            [query_TND.half(), key_TKD.half(), positions_T, cache_PC],
        ]
        if backend == "inductor_triton":
            # Inductor compiles each symbolic size as >= 2.
            return unsupported + [self.make_inputs((1, dims, "text"))[0]]
        return unsupported + [
            # A gradient the kernel would drop.
            [query_TND, key_TKD, positions_T, cache_PC.detach().requires_grad_(True)],
            [query_TND, key_TKD, positions_T, cache_PC.double()],
            [query_TND, key_TKD[1:], positions_T, cache_PC],
            [query_TND, key_TKD[..., 2:], positions_T, cache_PC],
            # A rotary width past the head dim.
            [query_TND[..., :32], key_TKD[..., :32], positions_T, cache_PC],
        ]

    def test_triton_layouts_in_place(self):
        # Every model's query and key are read in place (no copy).
        for model, dims in op.MODEL_DIMS.items():
            query_TND, key_TKD, _, _ = self.make_inputs((64, dims, "text"))[0]
            for x in (query_TND, key_TKD):
                with self.subTest(model=model):
                    self.assertIs(kernels.in_place(x, 2), x)

    def test_triton_misaligned_strided_and_negative(self):
        # A query one element into its storage (no 16-byte vectors), a key
        # whose heads sit at an odd stride, a key whose elements aren't
        # contiguous (copied first), output gradients that aren't contiguous,
        # and negative positions (from the cache's end, as eager indexing),
        # text and multimodal, give native's results.
        dims = op.MODEL_DIMS["Qwen3.5 4B"]
        for kind in ("text", "multimodal"):
            (query_TND, key_TKD, positions, cache_PC), tangents = self.make_inputs(
                (129, dims, kind)
            )

            def shifted(t):
                out = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
                return out[1:].view(t.shape).copy_(t)

            key = key_TKD.detach()
            odd_rows = torch.empty(129, 4, 257, dtype=torch.bfloat16, device="cuda")
            odd_rows = odd_rows[..., 1:].copy_(key)
            columns = key.transpose(1, 2).contiguous().transpose(1, 2)
            grad_query = tangents[0].transpose(0, 1).contiguous().transpose(0, 1)
            negative = positions - MAX_CONTEXT_LENGTH * (positions % 2)
            self.assertTrue((negative < 0).any())
            for name, query, key, pos, grads in [
                (
                    "misaligned",
                    shifted(query_TND.detach()),
                    key_TKD,
                    positions,
                    tangents,
                ),
                ("odd stride", query_TND, odd_rows, positions, tangents),
                ("strided columns", query_TND, columns, positions, tangents),
                (
                    "strided tangents",
                    query_TND,
                    key_TKD,
                    positions,
                    [grad_query, shifted(tangents[1])],
                ),
                ("negative positions", query_TND, key_TKD, negative, tangents),
            ]:
                with self.subTest(kind=kind, name=name):
                    primals = [
                        query.detach().requires_grad_(True),
                        key.detach().requires_grad_(True),
                        pos,
                        cache_PC,
                    ]
                    kw = self.scalars(None)
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, grads, backend="triton", **kw
                        ),
                        forward_backward(self.NATIVE, primals, grads, **kw),
                    )

    def test_triton_zero_gradients(self):
        # Native's backward adds the zero-padded gradients of each head's two
        # slices: every column of the gradient gets a + 0.0 (the rotated ones
        # after their cast), so -0 output gradients give +0.
        primals, tangents = self.make_inputs((129, op.MODEL_DIMS["Qwen3.5 4B"], "text"))
        tangents = [torch.full_like(t, -0.0) for t in tangents]
        kw = self.scalars(None)
        got = forward_backward(self._op, primals, tangents, backend="triton", **kw)
        want = forward_backward(self.NATIVE, primals, tangents, **kw)
        self.assertTrue(all((g.view(torch.int16) == 0).all() for g in want[2:]))
        self.assert_bitwise(got, want)

    def test_triton_saved_tensors(self):
        # The backward reads only the positions and the cache (no copies): the
        # inputs and outputs need not stay alive for it.
        primals = self.make_inputs((64, op.MODEL_DIMS["Qwen3.5 4B"], "text"))[0]
        query_out, _ = op.partial_rope(*primals, backend="triton", **self.scalars(None))
        positions, cache = query_out.grad_fn.saved_tensors
        self.assertEqual(
            [positions.data_ptr(), cache.data_ptr()],
            [primals[2].data_ptr(), primals[3].data_ptr()],
        )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. The specializations index with int64, so
        # they run heads spanning 2^31 elements too.
        kw = dict(device="meta", dtype=torch.bfloat16)
        num_tokens = 2**20
        query_TND = torch.empty(num_tokens, 16, 256, **kw)
        cache_PC = torch.empty(4096, 128, device="meta")
        for num_kv_heads, positions_shape, name in [
            (4, (num_tokens,), "bf16_text"),
            (1, (num_tokens,), "bf16_text_one_kv_head"),
            (4, (num_tokens, 3), "bf16_multimodal"),
            (1, (num_tokens, 3), "bf16_multimodal_one_kv_head"),
        ]:
            key_TKD = torch.empty(num_tokens, num_kv_heads, 256, **kw)
            positions = torch.empty(positions_shape, device="meta", dtype=torch.int64)
            primals = [query_TND, key_TKD, positions, cache_PC]
            self.assertEqual(
                REGION.specialization(primals, mrope_section=MROPE_SECTION), name
            )

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.qwen3_5.flavors import build_model_config
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        # The debug flavor's full attention with the production rotary width
        # and mrope_section; the method reads only those and the RoPE cache.
        config = next(
            layer.attention
            for layer in build_model_config(
                "debugmodel", parallelism=ParallelismConfig()
            ).layers
            if isinstance(layer.attention, Qwen35Attention.Config)
        )
        method = inspect.unwrap(Qwen35Attention._partial_rope)
        modules = {}

        def reference(query_TND, key_TKD, positions, cache_PC, *, mrope_section):
            rotary_dim = cache_PC.shape[-1] // 2
            key = (rotary_dim, tuple(mrope_section))
            if key not in modules:
                rope = dataclasses.replace(
                    config.rope,
                    dim=rotary_dim,
                    max_context_length=MAX_CONTEXT_LENGTH,
                    mrope_section=list(mrope_section),
                )
                with torch.device("cuda"):
                    modules[key] = dataclasses.replace(
                        config, rotary_dim=rotary_dim, rope=rope
                    ).build()
            attention = modules[key]
            attention.rope.cache = cache_PC
            return method(attention, query_TND, key_TKD, positions)

        return reference


if __name__ == "__main__":
    unittest.main()
