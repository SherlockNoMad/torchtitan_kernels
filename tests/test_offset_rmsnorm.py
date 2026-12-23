# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.offset_rmsnorm``."""

import inspect
import types
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import offset_rmsnorm as op

# (num_tokens, use): every use's dims at a few token counts.
CASES = [(t, use) for use in op.MODEL_DIMS for t in (256, 129, 2)]

# q_norm inputs that are the query half of Qwen35Attention's [query | gate] heads.
_GATED_QUERY_USES = {
    use
    for use in op.MODEL_DIMS
    if use.startswith(("Qwen3.5 ", "Qwen3.6 ", "Qwen3.8 ")) and use.endswith(" q_norm")
}


class TestOffsetRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.offset_rmsnorm)
    NATIVE = staticmethod(op.native_offset_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # weight_D

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, model)

    def make_inputs(self, case, seed=0):
        num_tokens, use = case
        dims = op.MODEL_DIMS[use]
        num_heads, dim = dims.get("H"), dims["D"]
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        if use in _GATED_QUERY_USES:
            x_TD = torch.randn(num_tokens, num_heads, 2 * dim, **kw)[..., :dim]
        elif use.endswith("indexer.q_layernorm"):
            # The query columns of the indexer's [query | key] projection.
            x_TD = torch.randn(num_tokens, (num_heads + 1) * dim, **kw)
            x_TD = x_TD[:, : num_heads * dim].unflatten(-1, (num_heads, dim))
        else:
            heads = () if num_heads is None else (num_heads,)
            x_TD = torch.randn(num_tokens, *heads, dim, **kw)
        x_TD.requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_D = (0.1 * torch.randn(dim, **kw)).requires_grad_(True)
        return [x_TD, weight_D], [torch.randn(x_TD.shape, **kw)]

    def scalars(self, case):
        return {"eps": 1e-6}  # every OffsetRMSNorm in torchtitan's flavors

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels, in every layout the models hand
        # over; inputs they don't take run native, through the triton backend
        # too.
        native = op.native_offset_rmsnorm
        kw = self.scalars(CASES[0])
        flat = (256, "Qwen3.5 9B attention_norm/ffn_norm/norm")
        (x_TD, weight_D), (grad_TD,) = self.make_inputs(flat)
        (x_THD, weight_HD), (grad_THD,) = self.make_inputs(
            (256, "Qwen4 35B-A3B q_norm")
        )
        cases = [
            (f"{use} at {t} tokens", *self.make_inputs((t, use)), False)
            for t, use in CASES
            if t == 256
        ] + [
            ("fewer than 16 rows", [x_TD[:15], weight_D], [grad_TD[:15]], True),
            ("fp32 x", [x_TD.float(), weight_D], [grad_TD.float()], True),
            ("fp16 weight", [x_TD, weight_D.half()], [grad_TD], True),
            (
                "D not a multiple of 128",
                [x_TD[:, :1000], weight_D[:1000]],
                [grad_TD[:, :1000]],
                False,
            ),
            ("D below 128", [x_TD[:, :64], weight_D[:64]], [grad_TD[:, :64]], True),
            (
                "x [H, T, D] in memory",
                [x_THD.transpose(0, 1).contiguous().transpose(0, 1), weight_HD],
                [grad_THD],
                True,
            ),
        ]
        for name, primals, tangents, uses_native in cases:
            with self.subTest(name), mock.patch.object(
                op, "native_offset_rmsnorm", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_forward_row_counts(self):
        # The forward picks its kernel and launch by the row count
        # (kernels.forward); each pick, on both sides of its bounds, is bitwise
        # with native.
        kw = self.scalars(CASES[0])
        uses = (
            "Qwen3.5 9B attention_norm/ffn_norm/norm",
            "Qwen3.5 27B attention_norm/ffn_norm/norm",
            "Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm",
            "Qwen3.6 27B (TP4) k_norm",
        )
        for use in uses:
            for t in (16, 128, 129, 512, 513, 1024, 1025, 4097, 8193):
                with self.subTest(use=use, tokens=t):
                    primals, tangents = self.make_inputs((t, use))
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, tangents, backend="triton", **kw
                        ),
                        forward_backward(
                            op.native_offset_rmsnorm, primals, tangents, **kw
                        ),
                    )

    def test_triton_keeps_denormals(self):
        # With eps = 0, a row below about 1e-19 has a denormal mean(x^2) + eps,
        # whose rsqrt native keeps finite; libdevice must not flush it to zero.
        # Every forward kernel: D = 4096 at 256 rows (shared memory), 1024
        # (ATen's lanes) and 2048 (blocks of rows), D = 8192 at 256 (512
        # lanes), and heads of D = 256.
        flat = "Qwen3.5 9B attention_norm/ffn_norm/norm"
        cases = [(256, flat), (1024, flat), (2048, flat)]
        cases += [(256, "Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm")]
        cases += [(256, "Qwen3.5 9B k_norm")]
        for t, use in cases:
            with self.subTest(use=use, tokens=t):
                primals, tangents = self.make_inputs((t, use))
                with torch.no_grad():
                    primals[0].mul_(1e-20)
                self.assert_bitwise(
                    forward_backward(
                        self._op, primals, tangents, backend="triton", eps=0.0
                    ),
                    forward_backward(
                        op.native_offset_rmsnorm, primals, tangents, eps=0.0
                    ),
                )

    def test_native_not_batch_invariant(self):
        # Why native claims no batch invariance; the contract's splits at the
        # production token counts happen to agree. At D 8192 the first k of 32
        # tokens alone get a different input gradient than in the batch for
        # some k (10 to 15 on GB300): the reduction schedule changes with the
        # number of rows.
        case = (32, "Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm")
        (x_TD, weight_D), tangents = self.make_inputs(case)
        kw = self.scalars(case)
        out_TD, grad_x_TD, _ = forward_backward(
            self._op, [x_TD, weight_D], tangents, **kw
        )
        mismatched = []
        for k in range(2, 32):
            [alone_x_TD] = self.slice_tokens([x_TD], k)
            alone_out_TD, alone_grad_x_TD, _ = forward_backward(
                self._op, [alone_x_TD, weight_D], self.slice_tokens(tangents, k), **kw
            )
            if not (
                torch.equal(alone_out_TD, out_TD[:k])
                and torch.equal(alone_grad_x_TD, grad_x_TD[:k])
            ):
                mismatched.append(k)
        self.assertTrue(mismatched)

    def torchtitan_reference(self):
        from torchtitan.models.qwen3_5.model import OffsetRMSNorm

        forward = inspect.unwrap(OffsetRMSNorm.forward)

        def reference(x_TD, weight_D, *, eps):
            with torch.device("cuda"):
                norm = OffsetRMSNorm.Config(dim=x_TD.shape[-1], eps=eps).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(norm, {"weight": weight_D}, (x_TD,))

        return reference


if __name__ == "__main__":
    unittest.main()
