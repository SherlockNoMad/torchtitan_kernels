# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.attention_residual``."""

import inspect
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import attention_residual as op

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
        # From 2048 tokens the forward runs fused.py's kernel.
        (2048, 4, True),
        (2048, 3, False),
    )
]


class TestAttentionResidual(OpContract, unittest.TestCase):
    OP = staticmethod(op.attention_residual)
    NATIVE = staticmethod(op.native_attention_residual)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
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
        dim = dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # Block sums grow with depth; the RMS norm sees entries of different scales.
        scale_N1 = torch.linspace(1, 4, num_entries, **kw).unsqueeze(-1)
        block_residual_TND = torch.randn(num_tokens, num_entries, dim, **kw) * scale_N1
        block_residual_TND.requires_grad_(True)
        partial_block_TD = (
            torch.randn(num_tokens, dim, **kw).requires_grad_(True)
            if has_partial
            else None
        )
        # The projection is zero-initialized; trained weights spread the softmax.
        projection_weight_1D = (0.02 * torch.randn(1, dim, **kw)).requires_grad_(True)
        norm_weight_D = (1 + 0.1 * torch.randn(dim, **kw)).requires_grad_(True)
        primals = [
            partial_block_TD,
            block_residual_TND,
            projection_weight_1D,
            norm_weight_D,
        ]
        return primals, [torch.randn(num_tokens, dim, **kw)]

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too.
        (partial_TD, residual_TND, proj_1D, norm_D), (grad_TD,) = self.make_inputs(
            CASES[0]
        )
        (_, residual_only_TND, _, _), _ = self.make_inputs(CASES[1])
        native = op.native_attention_residual
        kw = self.scalars(CASES[0])
        too_many_TND = residual_TND.repeat(1, 5, 1)  # 41 entries with the partial
        for name, primals, uses_native in [
            ("model case", [partial_TD, residual_TND, proj_1D, norm_D], False),
            ("no partial block", [None, residual_only_TND, proj_1D, norm_D], False),
            (
                "fp32 values",
                [partial_TD.float(), residual_TND.float(), proj_1D, norm_D],
                True,
            ),
            (
                "D % 4 != 0",
                [
                    partial_TD[:, :-2],
                    residual_TND[..., :-2],
                    proj_1D[:, :-2],
                    norm_D[:-2],
                ],
                True,
            ),
            (
                "fp16 weights",
                [partial_TD, residual_TND, proj_1D.half(), norm_D.half()],
                True,
            ),
            ("41 entries", [partial_TD, too_many_TND, proj_1D, norm_D], True),
            (
                "block residual [N, T, D] in memory, no partial block",
                [
                    None,
                    residual_only_TND.transpose(0, 1).contiguous().transpose(0, 1),
                    proj_1D,
                    norm_D,
                ],
                True,
            ),
        ]:
            out_dtype = primals[1].dtype
            tangents = [grad_TD[:, : primals[1].shape[-1]].to(out_dtype)]
            with self.subTest(name), mock.patch.object(
                op, "native_attention_residual", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_64bit_row_index(self):
        # The backward's column kernel does its row index math in 32 bits only
        # below ROWS32_LIMIT rows; with the limit at 0 its 64-bit path runs,
        # bit for bit with native.
        from torchtitan_kernels.kernels.triton.attention_residual import kernels

        (partial_TD, residual_TND, proj_1D, norm_D), tangents = self.make_inputs(
            CASES[0]
        )
        (_, residual_only_TND, _, _), _ = self.make_inputs(CASES[1])
        native = op.native_attention_residual
        kw = self.scalars(CASES[0])
        strided_TND = residual_TND.transpose(0, 1).contiguous().transpose(0, 1)
        for name, primals in [
            ("partial block", [partial_TD, residual_TND, proj_1D, norm_D]),
            ("no partial block", [None, residual_only_TND, proj_1D, norm_D]),
            (
                "block residual [N, T, D] in memory, partial block",
                [partial_TD, strided_TND, proj_1D, norm_D],
            ),
        ]:
            with self.subTest(name), mock.patch.object(kernels, "ROWS32_LIMIT", 0):
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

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


if __name__ == "__main__":
    unittest.main()
