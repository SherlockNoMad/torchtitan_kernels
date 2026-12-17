# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.attention_residual``."""

import inspect
import unittest

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import attention_residual as op
from torchtitan_kernels.kernels.inductor_triton.attention_residual import recipe, REGION

# The residual RMSNorm's eps in Kimi K3 and K3.1.
EPS = 1e-5

# (num_tokens, block-residual entries, has a partial block, dims). Kimi K3's 93
# layers make 8 blocks of 12: the block residual holds 1 to 8 entries, and a
# partial block (every layer but a block's first, and the output) adds one.
# The first case has a partial block: the contract reads primals[0].shape.
# Kimi K3 and K3.1 share their dims; each distinct dims run once.
_ALL_DIMS = list(op.MODEL_DIMS.values())
_DIMS = [dims for i, dims in enumerate(_ALL_DIMS) if dims not in _ALL_DIMS[:i]]
CASES = [
    (t, n, partial, dims)
    for dims in _DIMS
    for t, n, partial in (
        (256, 8, True),
        (256, 8, False),
        (129, 1, True),
        (129, 2, False),
        (2, 4, True),
    )
] + [(7, 5, True, {"D": 40}), (5, 3, False, {"D": 24})]


class TestAttentionResidual(OpContract, unittest.TestCase):
    OP = staticmethod(op.attention_residual)
    NATIVE = staticmethod(op.native_attention_residual)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The projection and norm weights.
    NON_TOKEN_PRIMALS = (2, 3)

    def scalars(self, case):
        return {"eps": EPS}

    def model_case(self, model, dims, num_tokens):
        # A full block residual and a partial block.
        return (num_tokens, 8, True, dims)

    def make_inputs(self, case, seed=0):
        num_tokens, num_entries, has_partial, dims = case
        torch.manual_seed(seed)
        # Block sums grow with depth, so the RMS norm sees entries of different
        # scales; the projection is zero-initialized, and trained weights
        # spread the softmax.
        primals = recipe.make_primals(
            num_tokens=num_tokens,
            num_entries=num_entries,
            has_partial=has_partial,
            dim=dims["D"],
        )
        tangent_TD = torch.randn(
            num_tokens, dims["D"], device="cuda", dtype=torch.bfloat16
        )
        return primals, [tangent_TD]

    def torchtitan_reference(self):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.models.kimi_k3.flavors import build_model_config
        from torchtitan.models.kimi_k3.model import AttentionResidual

        layer = build_model_config("Kimi-K3", parallelism=ParallelismConfig()).layers[1]
        attention_residual = AttentionResidual.Config().build()
        call = inspect.unwrap(AttentionResidual.__call__)

        class Residual(torch.nn.Module):
            """The layer's residual projection and norm, as torchtitan builds them."""

            def __init__(self):
                super().__init__()
                self.projection = layer.ffn_res_proj.build()
                self.norm = layer.ffn_res_norm.build()

            def forward(self, partial_block_TD, block_residual_TND):
                return call(
                    attention_residual,
                    partial_block_TD,
                    block_residual_TND,
                    self.projection,
                    self.norm,
                )

        residual = Residual().cuda()

        def reference(
            partial_block_TD,
            block_residual_TND,
            projection_weight_1D,
            norm_weight_D,
            *,
            eps,
        ):
            # torchtitan reads the eps from the norm.
            self.assertEqual(eps, residual.norm.eps)
            return torch.func.functional_call(
                residual,
                {
                    "projection.weight": projection_weight_1D,
                    "norm.weight": norm_weight_D,
                },
                (partial_block_TD, block_residual_TND),
            )

        return reference

    def unsupported_inputs(self, backend):
        dims = {"D": 64}
        partial_TD, block_TND, projection_1D, norm_D = self.make_inputs(
            (16, 4, True, dims)
        )[0]
        return [
            [partial_TD.float(), block_TND.float(), projection_1D, norm_D],
            # Entry-major block residual, [N, T, D] transposed.
            [partial_TD, block_TND.transpose(0, 1).contiguous().transpose(0, 1)]
            + [projection_1D, norm_D],
            # Inductor compiles each symbolic size as >= 2.
            [partial_TD[:1], block_TND[:1], projection_1D, norm_D],
        ]

    def test_int64_indexing(self):
        # Shapes only: meta tensors. 2^31 elements fail the int32
        # specializations' guards, so the int64 ones run, up to 1M tokens, at
        # the models' D and at another (the D-symbolic ones).
        kw = dict(device="meta", dtype=torch.bfloat16)
        for num_tokens, num_entries, has_partial, dim, name in [
            (2**15, 8, True, 7168, "bf16_partial_7168"),
            (2**16, 8, True, 7168, "bf16_partial_7168_int64_indexing"),
            (2**20, 8, True, 7168, "bf16_partial_7168_int64_indexing"),
            (2**20, 1, True, 7168, "bf16_partial_1_entry_7168_int64_indexing"),
            (2**20, 8, False, 7168, "bf16_7168_int64_indexing"),
            (2**20, 2, False, 7168, "bf16_7168_int64_indexing"),
            (2**15, 8, True, 4096, "bf16_partial"),
            (2**20, 8, True, 4096, "bf16_partial_int64_indexing"),
            (2**20, 1, True, 4096, "bf16_partial_1_entry_int64_indexing"),
            (2**20, 2, False, 4096, "bf16_int64_indexing"),
        ]:
            with self.subTest(num_tokens=num_tokens, num_entries=num_entries, dim=dim):
                primals = [
                    torch.empty(num_tokens, dim, **kw) if has_partial else None,
                    torch.empty(num_tokens, num_entries, dim, **kw),
                    torch.empty(1, dim, **kw),
                    torch.empty(dim, **kw),
                ]
                self.assertEqual(REGION.specialization(primals, eps=EPS), name)

    def test_inductor_triton_close_to_native(self):
        # Not bitwise: Inductor's fp32 reductions (over D, over the entries,
        # and the weights' gradients over tokens) add in their own order. The
        # bf16 output and gradients round the same fp32 values, so a few
        # differ by one bf16 step.
        for case in self.CASES:
            with self.subTest(case=case):
                primals, tangents = self.make_inputs(case)
                kw = self.scalars(case)
                got = forward_backward(
                    op.attention_residual,
                    primals,
                    tangents,
                    backend="inductor_triton",
                    **kw,
                )
                want = forward_backward(
                    op.native_attention_residual, primals, tangents, **kw
                )
                for g, w in zip(got, want, strict=True):
                    torch.testing.assert_close(g, w)


if __name__ == "__main__":
    unittest.main()
