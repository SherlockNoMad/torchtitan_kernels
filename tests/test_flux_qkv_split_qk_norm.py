# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_qkv_split_qk_norm``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import flux_qkv_split_qk_norm as op

KERNEL = "torchtitan_kernels.interfaces.flux_qkv_split_qk_norm.flux_qkv_split_qk_norm"

# Every Flux QKNorm's epsilon, query and key (RMSNorm.Config's default).
_FLUX_EPS = (1e-5, 1e-5)

# (num_images, seq_len, num_heads, head_dim, token_stride, (query_eps,
# key_eps)): every call site's dims at a few image counts, then shapes no
# recipe uses (one with distinct epsilons, one the norm's default).
CASES = list(
    dict.fromkeys(
        (b, seq_len, dims["H"], dims["K"], dims["token_stride"], _FLUX_EPS)
        for dims in op.MODEL_DIMS.values()
        for b, seq_len in ((4, dims["L"]), (3, 129), (1, 2))
    )
) + [(2, 33, 3, 128, 7 * 3 * 128, (1e-6, None)), (5, 7, 1, 128, 3 * 128, _FLUX_EPS)]


class TestFluxQkvSplitQkNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.flux_qkv_split_qk_norm)
    NATIVE = staticmethod(op.native_flux_qkv_split_qk_norm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1, 2)  # the norm weights

    def model_case(self, model, dims, num_tokens):
        # A recipe varies the images per microbatch; each has L tokens here.
        num_images = max(1, num_tokens // dims["L"])
        return (
            num_images,
            dims["L"],
            dims["H"],
            dims["K"],
            dims["token_stride"],
            _FLUX_EPS,
        )

    def make_inputs(self, case, seed=0):
        num_images, seq_len, num_heads, head_dim, token_stride, _ = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        channels = 3 * num_heads * head_dim
        # The single blocks' qkv is the first 3 * H * K channels of linear1's
        # output; the double blocks' is a whole projection output.
        qkv = torch.randn(num_images, seq_len, token_stride, **kw)[..., :channels]
        weights = [
            (1 + 0.1 * torch.randn(head_dim, device="cuda")).to(torch.bfloat16)
            for _ in range(2)
        ]
        shape = (num_images, seq_len, num_heads, head_dim)
        tangents = [torch.randn(shape, **kw) for _ in range(3)]
        primals = [p.requires_grad_(True) for p in (qkv, *weights)]
        return primals, tangents

    def scalars(self, case):
        query_eps, key_eps = case[-1]
        return dict(num_heads=case[2], query_eps=query_eps, key_eps=key_eps)

    def unsupported_inputs(self, backend):
        (qkv, query_weight_K, key_weight_K), _ = self.make_inputs(CASES[0])
        num_heads = CASES[0][2]
        return [
            [qkv.float(), query_weight_K.float(), key_weight_K.float()],  # fp32
            # A weight in another dtype or layout: native runs ATen's norm.
            [qkv, query_weight_K.float(), key_weight_K],
            [qkv, query_weight_K, torch.stack([key_weight_K] * 2, -1)[:, 0]],
            [qkv[..., : 3 * num_heads * 64], query_weight_K, key_weight_K],  # K = 64
            [torch.stack([qkv] * 2, -1)[..., 0], query_weight_K, key_weight_K],
            [qkv[:, :0], query_weight_K, key_weight_K],  # no tokens
        ]

    def test_triton_sliced_tangents(self):
        # The double blocks concatenate the text and image heads along L, so
        # each stream's output gradients are slices of the concat's.
        case = (3, 129, 24, 128, 9216, _FLUX_EPS)
        primals, tangents = self.make_inputs(case)
        tangents = [
            torch.cat([t, torch.randn_like(t[:, :7])], dim=1)[:, : t.shape[1]]
            for t in tangents
        ]
        self.assertFalse(tangents[0].is_contiguous())
        kw = self.scalars(case)
        self.assert_bitwise(
            forward_backward(self._op, primals, tangents, backend="triton", **kw),
            forward_backward(self.NATIVE, primals, tangents, **kw),
        )

    def test_triton_value_is_native_view(self):
        # v is native's view of qkv (same storage, offset and strides), not a
        # copy, eager and compiled, in both layouts; the bitwise checks can't
        # tell a copy from the view.
        layouts = {case[4] == 3 * case[2] * case[3]: case for case in CASES}
        for case in layouts.values():
            primals, _ = self.make_inputs(case)
            kw = self.scalars(case)
            want = self.NATIVE(*primals, **kw)[2]
            torch._dynamo.reset()
            compiled = torch.compile(self.OP, fullgraph=True)
            for name, fn in (("eager", self._op), ("compiled", compiled)):
                with self.subTest(case=case, run=name):
                    got = fn(*primals, backend="triton", **kw)[2]
                    self.assertEqual(
                        (got.untyped_storage().data_ptr(), got.storage_offset()),
                        (want.untyped_storage().data_ptr(), want.storage_offset()),
                    )
                    self.assertEqual(got.stride(), want.stride())

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _split_qkv_and_qk_norm runs the default backend
        # (triton) inside override_kernels, with the arguments it passes.
        if self.torchtitan_reference() is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.flux.layers import _split_qkv_and_qk_norm

        primals, tangents = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])
        triton = op._triton_flux_qkv_split_qk_norm
        with mock.patch.object(
            op, "_triton_flux_qkv_split_qk_norm", wraps=triton
        ) as spy:
            with override_kernels({"flux_qkv_split_qk_norm": KERNEL}):
                got = forward_backward(_split_qkv_and_qk_norm, primals, tangents, **kw)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                inspect.unwrap(_split_qkv_and_qk_norm), primals, tangents, **kw
            ),
        )

    def torchtitan_reference(self):
        # The kernel override point is SherlockNoMad/torchtitan#30's; before
        # it, torchtitan has no such function. torchtitan.models.flux imports
        # transformers for its text encoders: None without it.
        try:
            from torchtitan.models.flux.layers import _split_qkv_and_qk_norm
        except ImportError:
            return None
        return inspect.unwrap(_split_qkv_and_qk_norm)


if __name__ == "__main__":
    unittest.main()
