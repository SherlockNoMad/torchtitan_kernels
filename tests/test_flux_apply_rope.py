# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.flux_apply_rope``."""

import inspect
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import flux_apply_rope as op

_THETA = 10_000


# (num_images, seq_len, num_heads, head_dim, freqs_cis dtype): every recipe's
# dims (bf16 freqs, as FSDP casts them) at a few image counts, the same with
# EmbedND's fp32 freqs, then shapes no recipe uses.
CASES = list(
    dict.fromkeys(
        (b, seq_len, dims["H"], dims["K"], dtype)
        for dims in op.MODEL_DIMS.values()
        for b, seq_len in ((4, dims["L"]), (3, 129), (2, 2))
        for dtype in (torch.bfloat16, torch.float32)
    )
) + [(5, 7, 3, 32, torch.bfloat16), (2, 33, 1, 64, torch.float32)]


def _flux_freqs_cis(num_images, seq_len, head_dim, dtype):
    """``EmbedND``'s ``[B, L, 1, K / 2, 2, 2]`` rotations of Flux's position
    ids: text tokens at (0, 0, 0) (identity matrices, with a -0.0), then image
    patches at (0, row, column) of a 16-wide grid. Flux's axes split K = 128
    as (16, 56, 56); other K split in the same proportions."""
    num_text = seq_len // 2
    index_I = torch.arange(seq_len - num_text, device="cuda")
    image_I3 = torch.stack(
        [torch.zeros_like(index_I), index_I // 16, index_I % 16], dim=-1
    )
    ids_L3 = torch.cat([image_I3.new_zeros(num_text, 3), image_I3]).float()
    ids_BL3 = ids_L3.expand(num_images, seq_len, 3)
    axes_dim = (head_dim // 8, 7 * head_dim // 16, 7 * head_dim // 16)
    rotations = []
    for axis, dim in enumerate(axes_dim):
        # torchtitan's rope(): cos, -sin, sin, cos of position * omega.
        scale = torch.arange(0, dim, 2, dtype=torch.float32, device="cuda") / dim
        angles_BLF = ids_BL3[..., axis, None] * (1.0 / (_THETA**scale))
        cos, sin = torch.cos(angles_BLF), torch.sin(angles_BLF)
        rotations.append(torch.stack([cos, -sin, sin, cos], -1).unflatten(-1, (2, 2)))
    return torch.cat(rotations, dim=-3).unsqueeze(2).to(dtype)


def _with_signed_zeros(x):
    # Exact zeros of both signs, which a sum's order and its zero-init can
    # turn into the other sign.
    x.view(-1)[::7] = 0.0
    x.view(-1)[3::7] = -0.0
    return x


class TestFluxApplyRope(OpContract, unittest.TestCase):
    OP = staticmethod(op.flux_apply_rope)
    NATIVE = staticmethod(op.native_flux_apply_rope)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES

    def model_case(self, model, dims, num_tokens):
        # A recipe varies the images per microbatch; each has L tokens.
        num_images = max(2, num_tokens // dims["L"])
        return (num_images, dims["L"], dims["H"], dims["K"], torch.bfloat16)

    def make_inputs(self, case, seed=0):
        num_images, seq_len, num_heads, head_dim, freqs_dtype = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        shape = (num_images, seq_len, num_heads, head_dim)
        # Contiguous, as Flux's QKNorm (and the double blocks' text-image
        # concat) writes the queries and keys.
        xq, xk = (_with_signed_zeros(torch.randn(shape, **kw)) for _ in range(2))
        freqs_cis = _flux_freqs_cis(num_images, seq_len, head_dim, freqs_dtype)
        tangents = [_with_signed_zeros(torch.randn(shape, **kw)) for _ in range(2)]
        return [xq.requires_grad_(True), xk.requires_grad_(True), freqs_cis], tangents

    def torchtitan_reference(self):
        # The kernel override point is SherlockNoMad/torchtitan#25's (the
        # function is the same before it). torchtitan.models.flux imports
        # transformers for its text encoders: None without it.
        try:
            from torchtitan.models.flux.layers import apply_rope
        except ImportError:
            return None
        return inspect.unwrap(apply_rope)


if __name__ == "__main__":
    unittest.main()
