# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.complex_vision_rope``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, HAS_TORCHTITAN, OpContract
from torchtitan_kernels.interfaces import complex_vision_rope as op
from torchtitan_kernels.kernels.inductor_triton.complex_vision_rope import REGION
from torchtitan_kernels.kernels.triton.complex_vision_rope import kernels

KERNEL = "torchtitan_kernels.interfaces.complex_vision_rope.complex_vision_rope"

# (num_tokens, num_heads, head_dim, pair layout): every model's dims at a few
# patch counts, in its pair layout, then dims no model uses.
CASES = list(
    dict.fromkeys(
        (t, dims["H"], dims["D"], layout)
        for model, dims in op.MODEL_DIMS.items()
        for layout in ["interleaved" if model.startswith("Kimi") else "concatenated"]
        for t in (256, 129, 2)
    )
) + [(7, 3, 4, "interleaved"), (33, 5, 40, "concatenated")]

# Each image is a raster of patches this many rows and columns large; a
# packed microbatch is a run of them, so (row, column) restarts at (0, 0).
_IMAGE_ROWS, _IMAGE_COLUMNS = 23, 37
_THETA = 10000.0


def _rope_cache(num_tokens: int, head_dim: int, pair_layout: str) -> torch.Tensor:
    """``rope_cache`` as ``ComplexVisionRoPE`` gathers it, complex64
    ``[T, 1, D / 2]``: each token's column and row rotations, from the
    ``(row, column)`` positions of packed images' patches."""
    # ComplexVisionRoPE._precompute_cache, over the positions an image spans.
    inv_freq = 1.0 / (
        _THETA ** (torch.arange(0, head_dim, 4, dtype=torch.float32) / head_dim)
    )
    positions_P = torch.arange(max(_IMAGE_ROWS, _IMAGE_COLUMNS), dtype=torch.float32)
    angles = torch.outer(positions_P, inv_freq)
    table = torch.polar(torch.ones_like(angles), angles).cuda()
    # ComplexVisionRoPE._reshape_cache.
    patch_T = torch.arange(num_tokens, device="cuda") % (_IMAGE_ROWS * _IMAGE_COLUMNS)
    positions_T2 = torch.stack(
        [patch_T // _IMAGE_COLUMNS, patch_T % _IMAGE_COLUMNS], dim=-1
    )
    row, col = torch.view_as_real(table)[positions_T2].unbind(1)
    if pair_layout == "interleaved":
        rotation = torch.stack((col, row), dim=-2).flatten(-3, -2)
    else:
        rotation = torch.cat((col, row), dim=-2)
    return torch.view_as_complex(rotation).unsqueeze(1)


def _with_signed_zeros(x):
    # Exact zeros of both signs, whose products with s = 0 (position 0) and c
    # keep or lose their sign by the rounding order.
    x.view(-1)[::7] = 0.0
    x.view(-1)[3::7] = -0.0
    return x


class TestComplexVisionRoPE(OpContract, unittest.TestCase):
    OP = staticmethod(op.complex_vision_rope)
    NATIVE = staticmethod(op.native_complex_vision_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES

    def scalars(self, case):
        # Every caller passes inverse=False (RoPE.forward's default).
        return {"inverse": False}

    def model_case(self, model, dims, num_tokens):
        layout = "interleaved" if model.startswith("Kimi") else "concatenated"
        return (num_tokens, dims["H"], dims["D"], layout)

    def make_inputs(self, case, seed=0, *, with_key=True):
        num_tokens, num_heads, head_dim, pair_layout = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        shape = (num_tokens, num_heads, head_dim)
        # Contiguous: the q and k projections' outputs split into heads.
        query, key, tangent_q, tangent_k = (
            _with_signed_zeros(torch.randn(shape, **kw)) for _ in range(4)
        )
        rope_cache = _rope_cache(num_tokens, head_dim, pair_layout)
        if not with_key:
            return [query.requires_grad_(True), None, rope_cache], [tangent_q]
        primals = [query.requires_grad_(True), key.requires_grad_(True), rope_cache]
        return primals, [tangent_q, tangent_k]

    def torchtitan_reference(self):
        # SherlockNoMad/torchtitan#39 declares this the kernel override point;
        # torchtitan's kernel-override branch has the same function,
        # undecorated.
        try:
            from torchtitan.models.common.rope import ComplexVisionRoPE
        except ImportError:
            return None
        return inspect.unwrap(ComplexVisionRoPE.apply_rotary_emb)

    def unsupported_inputs(self, backend):
        (query, key, rope_cache), _ = self.make_inputs(CASES[0])
        unsupported = [
            [query, None, rope_cache],  # no key
            [query, key[:, 1:].contiguous(), rope_cache],  # query and key differ
            [query.half(), key.half(), rope_cache],
            [query.float(), key.float(), rope_cache],
            [query, key, rope_cache.to(torch.complex128)],
            [query.transpose(0, 1).contiguous().transpose(0, 1), key, rope_cache],
            # A gradient the kernels would drop.
            [query, key, rope_cache.detach().requires_grad_(True)],
        ]
        if backend == "inductor_triton":
            # Inductor compiles each symbolic size as >= 2.
            return unsupported + [[query[:1], key[:1], rope_cache[:1]]]
        return unsupported

    def test_inverse_unsupported(self):
        # Every caller rotates forward; the kernels don't take inverse=True.
        (query, key, rope_cache), _ = self.make_inputs(CASES[0])
        for backend in ("inductor_triton", "triton"):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                op.complex_vision_rope(
                    query, key, rope_cache, inverse=True, backend=backend
                )

    def test_triton_misaligned_pairs(self):
        # The triton kernel loads each bf16 pair as one int32: a query, key or
        # output gradient one element into its storage is copied to whole
        # pairs first, not read misaligned.
        (query, key, rope_cache), tangents = self.make_inputs(CASES[0])

        def shifted(t):
            out = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
            return out[1:].view(t.shape).copy_(t)

        primals = [shifted(query.detach()).requires_grad_(True), key, rope_cache]
        tangents = [tangents[0], shifted(tangents[1])]
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton"),
            forward_backward(self.NATIVE, primals, tangents),
        )

    def test_triton_saves_only_rope_cache(self):
        # The backward reads only rope_cache, as native's does: the inputs
        # and outputs must not stay alive for it.
        (query, key, rope_cache), _ = self.make_inputs(CASES[0])
        query_out, _ = op.complex_vision_rope(query, key, rope_cache, backend="triton")
        saved = query_out.grad_fn.saved_tensors
        self.assertEqual([t.data_ptr() for t in saved], [rope_cache.data_ptr()])

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Muse Glimmer 1.5's NaViT at 2^21 patches
        # is past 2^31 elements per tensor; the specialization indexes with
        # int64 and runs it.
        num_tokens = 2**21
        shape = (num_tokens, 16, 96)
        query = torch.empty(shape, device="meta", dtype=torch.bfloat16)
        rope_cache = torch.empty(
            num_tokens, 1, 48, device="meta", dtype=torch.complex64
        )
        self.assertEqual(
            REGION.specialization([query, query, rope_cache], inverse=False), "bf16"
        )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's ComplexVisionRoPE, called as VisionAttention calls it,
        # runs the default backend (triton) inside override_kernels, with the
        # arguments RoPE.forward passes, and its own body outside it.
        from torchtitan.distributed import kernel_override
        from torchtitan.models.common.rope import ComplexVisionRoPE

        if "complex_vision_rope" not in kernel_override._DECLARED:
            self.skipTest("torchtitan without SherlockNoMad/torchtitan#39")
        for pair_layout, num_heads, head_dim in [
            ("concatenated", 16, 96),
            ("interleaved", 16, 72),
        ]:
            with self.subTest(pair_layout=pair_layout):
                rope = ComplexVisionRoPE.Config(
                    dim=head_dim, max_context_length=64, pair_layout=pair_layout
                ).build()
                rope.cache = rope._precompute_cache().cuda()
                (query, key, _), tangents = self.make_inputs(
                    (300, num_heads, head_dim, pair_layout)
                )
                patch_T = torch.arange(300, device="cuda")
                positions_T2 = torch.stack([patch_T // 20, patch_T % 20], dim=-1)

                def rotate(query, key):
                    return rope(query, key, positions=positions_T2)

                with mock.patch.object(
                    kernels, "rotate", wraps=kernels.rotate
                ) as kernel_rotate:
                    with kernel_override.override_kernels(
                        {"complex_vision_rope": KERNEL}
                    ):
                        got = forward_backward(rotate, [query, key], tangents)
                    want = forward_backward(rotate, [query, key], tangents)
                # The forward and the backward.
                self.assertEqual(kernel_rotate.call_count, 2)
                self.assert_bitwise(got, want)

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_native_matches_torchtitan_query_only_and_inverse(self):
        # The contract's other inputs, which no caller passes: no key, and
        # the inverse rotation.
        reference = self.torchtitan_reference()
        if reference is None:
            self.skipTest("no torchtitan reference")
        for case in [(129, 16, 96, "concatenated"), (129, 12, 128, "interleaved")]:
            for with_key, inverse in [(False, False), (False, True), (True, True)]:
                with self.subTest(case=case, with_key=with_key, inverse=inverse):
                    primals, tangents = self.make_inputs(case, with_key=with_key)
                    self.assert_bitwise(
                        forward_backward(
                            self.NATIVE, primals, tangents, inverse=inverse
                        ),
                        forward_backward(reference, primals, tangents, inverse=inverse),
                    )


if __name__ == "__main__":
    unittest.main()
