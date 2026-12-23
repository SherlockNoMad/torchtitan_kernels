# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.silu_gated_rmsnorm``."""

import inspect
import types
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import silu_gated_rmsnorm as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestSiluGatedRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.silu_gated_rmsnorm)
    NATIVE = staticmethod(op.native_silu_gated_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_V

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        shape = (num_tokens, dims["H"], dims["V"])
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # The packed GDN kernel returns token-minor storage.
        x_THV = (
            torch.randn(dims["H"], dims["V"], num_tokens, **kw)
            .permute(2, 0, 1)
            .requires_grad_(True)
        )
        gate_THV = torch.randn(shape, **kw).requires_grad_(True)
        # preserve_dtype_params keeps the weight in fp32 under FSDP mixed precision.
        weight_V = 1.0 + 0.1 * torch.randn(dims["V"], device="cuda")
        weight_V.requires_grad_(True)
        return [x_THV, gate_THV, weight_V], [torch.randn(shape, **kw)]

    def scalars(self, case):
        return {"eps": 1e-6}  # GatedDeltaNet's norm in every Qwen3.5 flavor

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too.
        (x_THV, gate_THV, weight_V), (grad_THV,) = self.make_inputs(CASES[0])
        native = op.native_silu_gated_rmsnorm
        kw = self.scalars(CASES[0])
        for name, primals, tangents, uses_native in [
            ("model case", [x_THV, gate_THV, weight_V], [grad_THV], False),
            ("x contiguous", [x_THV.contiguous(), gate_THV, weight_V], [grad_THV], False),
            (
                "fp32 x and gate",
                [x_THV.float(), gate_THV.float(), weight_V],
                [grad_THV.float()],
                True,
            ),
            (
                "V != 128",
                [x_THV[..., :64], gate_THV[..., :64], weight_V[:64]],
                [grad_THV[..., :64]],
                True,
            ),
            ("fp16 weight", [x_THV, gate_THV, weight_V.half()], [grad_THV], True),
            (
                "x [T, V, H] in memory",
                [x_THV.permute(0, 2, 1).contiguous().permute(0, 2, 1), gate_THV, weight_V],
                [grad_THV],
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_silu_gated_rmsnorm", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_odd_row_counts(self):
        # Fewer rows than 16 per SM, an odd number: native's weight gradient
        # takes one block per row, and the backward's last program runs one
        # block where the others run two. No model's H is odd.
        kw = self.scalars(CASES[0])
        for num_tokens, heads in [(1, 1), (17, 3), (129, 5)]:
            (x_THV, gate_THV, weight_V), tangents = self.make_inputs(
                (num_tokens, {"H": heads, "V": 128})
            )
            for name, x in [("token-minor", x_THV), ("contiguous", x_THV.contiguous())]:
                with self.subTest(num_tokens=num_tokens, heads=heads, x=name):
                    primals = [x, gate_THV, weight_V]
                    self.assert_bitwise(
                        forward_backward(
                            self._op, primals, tangents, backend="triton", **kw
                        ),
                        forward_backward(
                            op.native_silu_gated_rmsnorm, primals, tangents, **kw
                        ),
                    )

    def test_triton_every_gate(self):
        # The kernels take a fast path for a call's gates when every |g| < 87
        # and libdevice's expf and div.rn otherwise. Every bf16 gate, shuffled
        # so calls mix both and in order so whole calls take the fast path,
        # forward and backward bitwise with native, both x layouts, with a
        # bf16 and an fp32 weight.
        torch.manual_seed(0)
        kw = {"device": "cuda", "dtype": torch.bfloat16}
        every = (
            torch.arange(65536, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
            .cuda()
        )
        shuffled = every[torch.randperm(65536, device="cuda")]
        eps = self.scalars(CASES[0])
        for name, gate_THV in [
            ("shuffled", shuffled.view(64, 8, 128)),
            ("in order", every.view(128, 4, 128)),
        ]:
            x_THV = torch.randn(gate_THV.shape, **kw)
            grad_THV = torch.randn(gate_THV.shape, **kw)
            token_minor = x_THV.permute(1, 2, 0).contiguous().permute(2, 0, 1)
            for x_name, x in [("contiguous", x_THV), ("token-minor", token_minor)]:
                for wdtype in (torch.bfloat16, torch.float32):
                    weight_V = (1.0 + 0.1 * torch.randn(128, device="cuda")).to(wdtype)
                    primals = [x, gate_THV, weight_V]
                    with self.subTest(name, x=x_name, weight=wdtype):
                        self.assert_bitwise(
                            forward_backward(
                                self._op, primals, [grad_THV], backend="triton", **eps
                            ),
                            forward_backward(
                                op.native_silu_gated_rmsnorm, primals, [grad_THV], **eps
                            ),
                        )

    def test_triton_misaligned(self):
        # Tensors 2 and 4 bytes past a 16-byte boundary (a storage offset of
        # 1 or 2 elements), forward and backward bitwise with native, x
        # contiguous and token-minor, with a bf16 and an fp32 weight: the
        # kernels load rows as int32 pairs of bf16, so a 2-byte offset is
        # copied first (it faulted them before).
        (x_THV, gate_THV, weight_V), (grad_THV,) = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])

        def misaligned(t, offset):
            # t's values and strides, offset elements into a fresh buffer
            flat = torch.empty(t.numel() + offset, device=t.device, dtype=t.dtype)
            out = flat.as_strided(t.shape, t.stride(), offset)
            out.copy_(t.detach())
            return out.requires_grad_(t.requires_grad)

        for offset in (1, 2):
            for x_layout, x in [
                ("contiguous", x_THV.contiguous()),
                ("token-minor", x_THV),
            ]:
                for weight in (weight_V, weight_V.detach().bfloat16()):
                    weight = weight.detach().requires_grad_(True)
                    primals = [misaligned(t, offset) for t in (x, gate_THV, weight)]
                    tangents = [misaligned(grad_THV, offset)]
                    with self.subTest(offset=offset, x=x_layout, weight=weight.dtype):
                        got = forward_backward(
                            self._op, primals, tangents, backend="triton", **kw
                        )
                        want = forward_backward(
                            op.native_silu_gated_rmsnorm, primals, tangents, **kw
                        )
                        self.assert_bitwise(got, want)

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import SiLU
        from torchtitan.models.common.norm import GatedRMSNorm

        forward = inspect.unwrap(GatedRMSNorm.forward)

        def reference(x_THV, gate_THV, weight_V, *, eps):
            with torch.device("cuda"):
                norm = GatedRMSNorm.Config(
                    dim=x_THV.shape[-1], eps=eps, activation_fn=SiLU.Config()
                ).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(
                norm, {"weight": weight_V}, (x_THV, gate_THV)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
