# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_qkv_split_qk_norm``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import flux_qkv_split_qk_norm as op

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
