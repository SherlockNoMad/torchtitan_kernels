# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_cat_attn_gelu``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import flux_cat_attn_gelu as op

# (num_images, seq_len, model dim, MLP hidden dim): every recipe's dims at a
# few image counts, then shapes no recipe uses.
CASES = list(
    dict.fromkeys(
        (b, seq_len, dims["D"], dims["F"])
        for dims in op.MODEL_DIMS.values()
        for b, seq_len in ((4, dims["L"]), (3, 129), (2, 2))
    )
) + [(5, 7, 48, 192), (2, 33, 40, 24)]


def _with_edge_values(x):
    # Exact zeros of both signs and bf16 subnormals, which tanh's flushing
    # and sign handling can change.
    flat = x.view(-1)
    flat[::11] = 0.0
    flat[3::11] = -0.0
    flat[5::11] = 2.0**-130
    flat[7::11] = -(2.0**-127)
    return x


class TestFluxCatAttnGelu(OpContract, unittest.TestCase):
    OP = staticmethod(op.flux_cat_attn_gelu)
    NATIVE = staticmethod(op.native_flux_cat_attn_gelu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # A recipe varies the images per microbatch; each has L tokens.
        num_images = max(2, num_tokens // dims["L"])
        return (num_images, dims["L"], dims["D"], dims["F"])

    def make_inputs(self, case, seed=0):
        num_images, seq_len, model_dim, hidden_dim = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # The contiguous attention output, and the last F columns of linear1's
        # [B, L, 3 * D + F] output (after q, k and v).
        attn_BLD = torch.randn(num_images, seq_len, model_dim, **kw)
        linear1_BLC = torch.randn(num_images, seq_len, 3 * model_dim + hidden_dim, **kw)
        mlp_BLF = _with_edge_values(linear1_BLC)[..., 3 * model_dim :]
        tangent_BLC = torch.randn(num_images, seq_len, model_dim + hidden_dim, **kw)
        # detach: the view becomes a leaf.
        primals = [attn_BLD.requires_grad_(True), mlp_BLF.detach().requires_grad_(True)]
        return primals, [_with_edge_values(tangent_BLC)]

    def slice_tokens(self, tensors, k):
        # Copies with the same strides and storage offset: a k-image batch's
        # mlp_BLF is also the last F columns of linear1's output, which a
        # dense copy loses.
        copies = []
        for t in tensors:
            t = t[:k]
            end = sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
            buffer = t.new_empty(t.storage_offset() + end)
            copies.append(
                buffer.as_strided(t.shape, t.stride(), t.storage_offset()).copy_(t)
            )
        return copies

    def torchtitan_reference(self):
        # The kernel override point is SherlockNoMad/torchtitan#26's; before
        # it, SingleStreamBlock inlined the concat. torchtitan.models.flux
        # imports transformers for its text encoders: None without it.
        try:
            from torchtitan.models.flux.layers import _cat_attn_and_gelu
        except ImportError:
            return None
        return inspect.unwrap(_cat_attn_and_gelu)


if __name__ == "__main__":
    unittest.main()
