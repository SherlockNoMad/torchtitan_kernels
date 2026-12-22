# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.cos_sin_rope``."""

import inspect
import unittest

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from rope_inputs import cos_sin_cache, MAX_CONTEXT_LENGTH, packed_positions
from torchtitan_kernels.interfaces import cos_sin_rope as op
from torchtitan_kernels.kernels.inductor_triton.cos_sin_rope import REGION
from torchtitan_kernels.kernels.triton.cos_sin_rope import kernels

# (num_tokens, model, dims, with positions): every model's dims at a few token
# counts, with positions, as torchtitan's models call the op.
CASES = [
    (t, name, dims, True) for name, dims in op.MODEL_DIMS.items() for t in (256, 129, 2)
]
# Calls without positions (token t at position t), which only native supports.
NO_POSITION_CASES = [
    (t, "Qwen3 8B", op.MODEL_DIMS["Qwen3 8B"], False) for t in (256, 129)
]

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
    REGION = REGION
    CASES = CASES
    # Widths no model uses (generate checks them bitwise with native there).
    UNRUN_KERNELS = ("bf16", "bf16_partial", "bf16_partial_one_kv_head")
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}
    NON_TOKEN_PRIMALS = (3,)  # the cache, indexed by position

    def slice_tokens(self, tensors, k):
        # Copies with the same strides: a k-token batch's query and key are
        # also the first R channels of wider heads, which a dense copy loses.
        return [
            (
                torch.empty_strided(
                    t[:k].shape, t.stride(), dtype=t.dtype, device=t.device
                ).copy_(t[:k])
                if isinstance(t, torch.Tensor)
                else t
            )
            for t in tensors
        ]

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

    def unsupported_inputs(self, backend):
        case = (64, "Qwen3 8B", op.MODEL_DIMS["Qwen3 8B"], True)
        query_TNR, key_TKR, positions_T, cache_PC = self.make_inputs(case)[0]
        unsupported = [
            [query_TNR, key_TKR, None, cache_PC],
            [query_TNR, key_TKR, positions_T.int(), cache_PC],
            [query_TNR.half(), key_TKR.half(), positions_T, cache_PC],
        ]
        if backend == "inductor_triton":
            return unsupported + [
                [query_TNR, None, positions_T, cache_PC],
                # Inductor compiles each symbolic size as >= 2.
                self.make_inputs((1, *case[1:]))[0],
            ]
        return unsupported + [
            # A gradient the kernel would drop.
            [query_TNR, key_TKR, positions_T, cache_PC.detach().requires_grad_(True)],
            [query_TNR, key_TKR, positions_T, cache_PC.double()],
            [query_TNR, key_TKR[..., 2:], positions_T, cache_PC],
            [query_TNR, key_TKR[1:], positions_T, cache_PC],
        ]

    def test_triton_layouts_in_place(self):
        # Every model's query and key, the first R columns of wider heads
        # included, are read in place (no copy).
        for model, dims in op.MODEL_DIMS.items():
            case = self.model_case(model, dims, 64)
            query_TNR, key_TKR, _, _ = self.make_inputs(case)[0]
            for x in (query_TNR, key_TKR):
                with self.subTest(model=model):
                    self.assertIs(kernels.in_place(x, 1), x)

    def test_triton_misaligned_and_strided(self):
        # A query one element into its storage (no 16-byte vectors), a key
        # whose rows sit at an odd stride, a key whose elements aren't
        # contiguous (copied first), and output gradients that aren't
        # contiguous give native's results.
        case = (129, "Qwen3 8B", op.MODEL_DIMS["Qwen3 8B"], True)
        (query_TNR, key_TKR, positions_T, cache_PC), tangents = self.make_inputs(case)

        def shifted(t):
            out = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
            return out[1:].view(t.shape).copy_(t)

        odd_rows = torch.empty(129, 8, 129, dtype=torch.bfloat16, device="cuda")
        odd_rows = odd_rows[..., 1:].copy_(key_TKR.detach())
        columns = key_TKR.detach().transpose(1, 2).contiguous().transpose(1, 2)
        grad_query = tangents[0].transpose(0, 1).contiguous().transpose(0, 1)
        for name, query, key, grads in [
            ("misaligned", shifted(query_TNR.detach()), key_TKR, tangents),
            ("odd stride", query_TNR, odd_rows, tangents),
            ("strided columns", query_TNR, columns, tangents),
            (
                "strided tangents",
                query_TNR,
                key_TKR,
                [grad_query, shifted(tangents[1])],
            ),
        ]:
            with self.subTest(name=name):
                primals = [
                    query.detach().requires_grad_(True),
                    key.detach().requires_grad_(True),
                    positions_T,
                    cache_PC,
                ]
                self.assert_bitwise(
                    forward_backward(self._op, primals, grads, backend="triton"),
                    forward_backward(self.NATIVE, primals, grads),
                )

    def test_triton_query_only_and_negative_positions(self):
        # No key (only the query is rotated), and negative positions, which
        # count from the cache's end as eager indexing does.
        for model in ("Qwen3 8B", "Qwen3.6 27B (TP4)"):
            case = (129, model, op.MODEL_DIMS[model], True)
            primals, tangents = self.make_inputs(case)
            negative = primals[2] - MAX_CONTEXT_LENGTH * (primals[2] % 2)
            self.assertTrue((negative < 0).any())
            for name, args, grads in [
                ("query only", [primals[0], None, *primals[2:]], tangents[:1]),
                ("negative", [*primals[:2], negative, primals[3]], tangents),
            ]:
                with self.subTest(model=model, name=name):
                    self.assert_bitwise(
                        forward_backward(self._op, args, grads, backend="triton"),
                        forward_backward(self.NATIVE, args, grads),
                    )

    def test_triton_zero_gradients(self):
        # Native's backward adds cat's two zero-padded slice gradients before
        # the cos term, which turns a -0 into +0: -0 output gradients give +0
        # where both terms are -0 (the kernel's "+ 0.0").
        case = (129, "Qwen3 8B", op.MODEL_DIMS["Qwen3 8B"], True)
        primals, tangents = self.make_inputs(case)
        tangents = [torch.full_like(t, -0.0) for t in tangents]
        got = forward_backward(self._op, primals, tangents, backend="triton")
        want = forward_backward(self.NATIVE, primals, tangents)
        self.assertTrue(any((g.view(torch.int16) == 0).any() for g in want[2:]))
        self.assert_bitwise(got, want)

    def test_triton_saved_tensors(self):
        # The backward reads only the positions and the cache (no copies): the
        # inputs and outputs need not stay alive for it.
        case = (64, "Qwen3 8B", op.MODEL_DIMS["Qwen3 8B"], True)
        query_TNR, key_TKR, positions_T, cache_PC = self.make_inputs(case)[0]
        for key in (key_TKR, None):
            with self.subTest(key=key is not None):
                out = op.cos_sin_rope(
                    query_TNR, key, positions_T, cache_PC, backend="triton"
                )
                out = out if key is None else out[0]
                positions, cache = out.grad_fn.saved_tensors
                self.assertEqual(
                    [positions.data_ptr(), cache.data_ptr()],
                    [positions_T.data_ptr(), cache_PC.data_ptr()],
                )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_native_matches_torchtitan_without_positions(self):
        reference = self.torchtitan_reference()
        for case in NO_POSITION_CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                self.assert_bitwise(
                    forward_backward(op.native_cos_sin_rope, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Query heads spanning 2^31 elements: every
        # specialization indexes with int64 (avoid_32bit_indexing_guards), so
        # a model's head counts run their constant-head specialization, and
        # head counts no model runs (16 heads, 4 key heads at R = 128) the
        # layout's dynamic one.
        kw = dict(device="meta", dtype=torch.bfloat16)
        num_tokens = 2**20
        positions_T = torch.empty(num_tokens, device="meta", dtype=torch.int64)
        query_TNW = torch.empty(num_tokens, 16, 256, **kw)
        for query_TNR, key_TKR, name in [
            (
                torch.empty(num_tokens, 16, 128, **kw),
                torch.empty(num_tokens, 4, 128, **kw),
                "bf16_r128",
            ),
            (
                torch.empty(num_tokens, 64, 64, **kw),
                torch.empty(num_tokens, 8, 64, **kw),
                "bf16_r64_h64_kv8",
            ),
            (
                query_TNW[..., :64],
                torch.empty(num_tokens, 4, 256, **kw)[..., :64],
                "bf16_partial_r64_h16_kv4",
            ),
            (
                query_TNW[..., :64],
                torch.empty(num_tokens, 1, 256, **kw)[..., :64],
                "bf16_partial_r64_one_kv_head_h16",
            ),
        ]:
            cache_PC = torch.empty(4096, 2 * query_TNR.shape[-1], device="meta")
            primals = [query_TNR, key_TKR, positions_T, cache_PC]
            self.assertEqual(REGION.specialization(primals), name)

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
