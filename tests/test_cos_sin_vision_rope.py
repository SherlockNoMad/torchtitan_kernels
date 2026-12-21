# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.cos_sin_vision_rope``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import cos_sin_vision_rope as op
from torchtitan_kernels.kernels.triton.cos_sin_vision_rope import kernels

KERNEL = "torchtitan_kernels.interfaces.cos_sin_vision_rope.cos_sin_vision_rope"

# (num_tokens, num_heads, head_dim): every model's dims at a few patch
# counts, then dims no model uses.
CASES = list(
    dict.fromkeys(
        (t, dims["H"], dims["D"])
        for dims in op.MODEL_DIMS.values()
        for t in (256, 129, 2)
    )
) + [(7, 3, 4), (33, 5, 40)]

# Each image is a raster of patches this many rows and columns large; a
# packed microbatch is a run of them, so (row, column) restarts at (0, 0).
_IMAGE_ROWS, _IMAGE_COLUMNS = 23, 37
_THETA = 10000.0


def _rope_cache(num_tokens: int, head_dim: int) -> torch.Tensor:
    """``rope_cache`` as ``CosSinVisionRoPE`` builds it, fp32 ``[T, 1, 2D]``:
    each patch's row and column angles, concatenated and repeated once,
    then their cos and sin, from the ``(row, column)`` positions of packed
    images' patches."""
    # CosSinVisionRoPE._precompute_cache, over the positions an image spans.
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        _THETA ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim)
    )
    positions_P = torch.arange(max(_IMAGE_ROWS, _IMAGE_COLUMNS), dtype=torch.float32)
    table = torch.outer(positions_P, inv_freq).cuda()
    # CosSinVisionRoPE._reshape_cache.
    patch_T = torch.arange(num_tokens, device="cuda") % (_IMAGE_ROWS * _IMAGE_COLUMNS)
    positions_T2 = torch.stack(
        [patch_T // _IMAGE_COLUMNS, patch_T % _IMAGE_COLUMNS], dim=-1
    )
    angles = table[positions_T2].flatten(1, 2)
    angles = torch.cat((angles, angles), dim=-1)
    return torch.cat((angles.cos(), angles.sin()), dim=-1).unsqueeze(1)


def _with_signed_zeros(x):
    # Exact zeros of both signs, whose products with sin = 0 (position 0)
    # keep or lose their sign by the rounding order.
    x.view(-1)[::7] = 0.0
    x.view(-1)[3::7] = -0.0
    return x


class TestCosSinVisionRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.cos_sin_vision_rope)
    NATIVE = staticmethod(op.native_cos_sin_vision_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def scalars(self, case):
        # Every caller passes inverse=False (RoPE.forward's default).
        return {"inverse": False}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims["H"], dims["D"])

    def make_inputs(self, case, seed=0, *, with_key=True):
        num_tokens, num_heads, head_dim = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        shape = (num_tokens, num_heads, head_dim)
        # Contiguous: the q and k projections' outputs split into heads.
        query, key, tangent_q, tangent_k = (
            _with_signed_zeros(torch.randn(shape, **kw)) for _ in range(4)
        )
        rope_cache = _rope_cache(num_tokens, head_dim)
        if not with_key:
            return [query.requires_grad_(True), None, rope_cache], [tangent_q]
        primals = [query.requires_grad_(True), key.requires_grad_(True), rope_cache]
        return primals, [tangent_q, tangent_k]

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#21 declares this the kernel override point;
        # torchtitan's kernel-override branch has the same function,
        # undecorated.
        try:
            from torchtitan.models.common.rope import CosSinVisionRoPE
        except ImportError:
            return None
        return inspect.unwrap(CosSinVisionRoPE.apply_rotary_emb)

    def unsupported_inputs(self, backend):
        (query, key, rope_cache), _ = self.make_inputs(CASES[0])
        return [
            [query, None, rope_cache],  # no key
            [query, key[:, 1:], rope_cache],  # query and key differ
            [query.half(), key.half(), rope_cache],
            [query.float(), key.float(), rope_cache],
            [query, key, rope_cache.double()],
            [query, key, rope_cache[..., : query.shape[-1]]],  # a cos-only cache
            [query, key, rope_cache.expand(-1, 2, -1)],  # [T, 2, 2D]
            # A non-contiguous cache.
            [query, key, rope_cache.transpose(0, 2).contiguous().transpose(0, 2)],
            [query[..., :-1], key[..., :-1], rope_cache[..., :-2]],  # odd D
            # A gradient the kernel would drop.
            [query, key, rope_cache.detach().requires_grad_(True)],
        ]

    def test_inverse_unsupported(self):
        # Like native and torchtitan, the kernel has no inverse rotation.
        (query, key, rope_cache), _ = self.make_inputs(CASES[0])
        with self.assertRaises(NotImplementedError):
            op.cos_sin_vision_rope(
                query, key, rope_cache, inverse=True, backend="triton"
            )

    def test_triton_strided_layouts(self):
        # The kernel reads a query, key or output gradient whose heads are
        # contiguous rows at any patch stride (q, k, v split from one packed
        # projection; dq, dk from a packed gradient) in place, and copies
        # other layouts (head-major storage) first.
        num_tokens, num_heads, head_dim = 129, 16, 72
        (query, key, rope_cache), (tangent_q, tangent_k) = self.make_inputs(
            (num_tokens, num_heads, head_dim)
        )

        def packed(t):
            out = torch.empty(
                num_tokens, 3, num_heads, head_dim, dtype=t.dtype, device=t.device
            )
            return out[:, 1].copy_(t)

        def head_major(t):
            return t.transpose(0, 1).contiguous().transpose(0, 1)

        for layout in (packed, head_major):
            with self.subTest(layout=layout.__name__):
                primals = [
                    layout(query.detach()).requires_grad_(True),
                    layout(key.detach()).requires_grad_(True),
                    rope_cache,
                ]
                tangents = [layout(tangent_q), layout(tangent_k)]
                self.assert_bitwise(
                    forward_backward(self._op, primals, tangents, backend="triton"),
                    forward_backward(self.NATIVE, primals, tangents),
                )

    def test_triton_saves_only_rope_cache(self):
        # The backward reads only rope_cache, as native's does: the inputs
        # and outputs must not stay alive for it.
        (query, key, rope_cache), _ = self.make_inputs(CASES[0])
        query_out, _ = op.cos_sin_vision_rope(query, key, rope_cache, backend="triton")
        saved = query_out.grad_fn.saved_tensors
        self.assertEqual([t.data_ptr() for t in saved], [rope_cache.data_ptr()])

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's CosSinVisionRoPE, called as VisionAttention calls it,
        # runs the default backend (triton) inside override_kernels, with the
        # arguments RoPE.forward passes, and its own body outside it.
        from torchtitan.distributed import kernel_override
        from torchtitan.models.common.rope import CosSinVisionRoPE

        if "cos_sin_vision_rope" not in kernel_override._DECLARED:
            self.skipTest("torchtitan without SherlockNoMad/torchtitan#21")
        for num_heads, head_dim in [(16, 72), (4, 72), (12, 64)]:
            with self.subTest(num_heads=num_heads, head_dim=head_dim):
                rope = CosSinVisionRoPE.Config(
                    dim=head_dim, max_context_length=64
                ).build()
                rope.cache = rope._precompute_cache().cuda()
                (query, key, _), tangents = self.make_inputs((300, num_heads, head_dim))
                patch_T = torch.arange(300, device="cuda")
                positions_T2 = torch.stack([patch_T // 20, patch_T % 20], dim=-1)

                def rotate(query, key):
                    return rope(query, key, positions=positions_T2)

                with mock.patch.object(
                    kernels, "rotate", wraps=kernels.rotate
                ) as kernel_rotate:
                    with kernel_override.override_kernels(
                        {"cos_sin_vision_rope": KERNEL}
                    ):
                        got = forward_backward(rotate, [query, key], tangents)
                    want = forward_backward(rotate, [query, key], tangents)
                # The forward and the backward.
                self.assertEqual(kernel_rotate.call_count, 2)
                self.assert_bitwise(got, want)

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_native_matches_torchtitan_query_only_and_inverse(self):
        # The contract's other inputs, which no caller passes: no key (the
        # query alone), and the inverse rotation, which both raise for.
        reference = self.torchtitan_reference()
        if reference is None:
            self.skipTest("no torchtitan reference")
        for case in [(129, 16, 72), (129, 12, 64)]:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case, with_key=False)
                self.assert_bitwise(
                    forward_backward(self.NATIVE, primals, tangents),
                    forward_backward(reference, primals, tangents),
                )
                primals, _ = self.make_inputs(case)
                for fn in (self.NATIVE, reference, self.OP):
                    with self.assertRaises(NotImplementedError):
                        fn(*primals, inverse=True)


if __name__ == "__main__":
    unittest.main()
