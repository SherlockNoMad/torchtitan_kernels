# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.swiglu``."""

import inspect
import unittest

import torch
from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import swiglu as op
from torchtitan_kernels.kernels.inductor_triton.swiglu import recipe, REGION
from torchtitan_kernels.kernels.triton import swiglu as triton_op

# (num_tokens, dims): every model's dims at a few token counts, then shapes no
# model uses.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)] + [
    (7, {"F": 3}),
    (2, {"F": 2}),
]


class TestSwiglu(OpContract, unittest.TestCase):
    OP = staticmethod(op.swiglu)
    NATIVE = staticmethod(op.native_swiglu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def make_inputs(self, case, seed=0, dtype=torch.bfloat16):
        num_tokens, dims = case
        torch.manual_seed(seed)
        primals = recipe.make_primals(
            num_tokens=num_tokens, hidden_dim=dims["F"], dtype=dtype
        )
        tangent = torch.randn(num_tokens, dims["F"], device="cuda")
        return primals, [tangent.to(dtype)]

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import SwiGLU

        activation = SwiGLU.Config().build()
        call = inspect.unwrap(SwiGLU.__call__)
        return lambda gate_up_T2F: call(activation, gate_up_T2F)

    def unsupported_inputs(self, backend):
        gate_up_2TF = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)
        unsupported = [
            self.make_inputs((64, {"F": 128}), dtype=torch.float16)[0],
            [gate_up_2TF.transpose(0, 1)],  # gate and up not interleaved by token
        ]
        if backend == "triton":
            gate_up_T2F = self.make_inputs((64, {"F": 128}))[0][0]
            return unsupported + [
                [gate_up_T2F.detach().cpu()],
                [gate_up_T2F[:, :, :64]],  # rows wider than 2 F
                [gate_up_T2F.reshape(64, 1, 256)],
            ]
        return unsupported + [
            # Inductor compiles each symbolic size as >= 2.
            self.make_inputs((1, {"F": 128}))[0],
            self.make_inputs((64, {"F": 1}))[0],
        ]

    def test_offsets_ignored(self):
        # Routed experts pass offsets; every backend computes every row.
        primals, tangents = self.make_inputs((256, {"F": 512}))
        offsets = torch.tensor([100, 200], device="cuda", dtype=torch.int32)
        for backend in ("native", "inductor_triton", "triton"):
            with self.subTest(backend=backend):
                self.assert_bitwise(
                    forward_backward(
                        op.swiglu, primals, tangents, offsets=offsets, backend=backend
                    ),
                    forward_backward(op.native_swiglu, primals, tangents),
                )

    def _assert_triton_matches_native(self, gate_up_T2F, grad_TF):
        primals = [gate_up_T2F.detach().requires_grad_(True)]
        self.assert_bitwise(
            forward_backward(self._op, primals, [grad_TF], backend="triton"),
            forward_backward(self.NATIVE, primals, [grad_TF]),
        )

    @staticmethod
    def _every_bf16():
        # Every bf16 bit pattern: signed zeros, denormals, infinities, NaNs.
        bits = torch.arange(-(2**15), 2**15, dtype=torch.int32, device="cuda")
        return bits.to(torch.int16).view(torch.bfloat16)

    def test_triton_every_gate(self):
        # Every bf16 gate, in order (at 8 tokens a thread's block is 8
        # consecutive bit patterns: the fast path for nearly every |g| < 87)
        # and shuffled (blocks that mix in the full path's |g| >= 87 and
        # NaN), against up values and output gradients of random bits.
        torch.manual_seed(0)
        every = self._every_bf16()
        for name, gate in [
            ("in order", every),
            ("shuffled", every[torch.randperm(every.numel(), device="cuda")]),
        ]:
            # 8 tokens of F = 8192 run the forward's small launch shape, 2048
            # the large one.
            for num_tokens in (8, 2048):
                with self.subTest(order=name, num_tokens=num_tokens):
                    gate_TF = gate.view(-1, 8192).repeat(num_tokens // 8, 1)
                    up_TF, grad_TF = (
                        torch.randint_like(
                            gate_TF, -(2**15), 2**15, dtype=torch.int16
                        ).view(torch.bfloat16)
                        for _ in range(2)
                    )
                    self._assert_triton_matches_native(
                        torch.stack([gate_TF, up_TF], 1), grad_TF
                    )

    def test_triton_silu_backward_fma(self):
        # ATen's SiLU backward contracts 1 + g * (1 - sigmoid(g)) into an fma
        # (nvcc): at these gates and subnormal gradients of the SiLU (here
        # the output gradient, with up = 1) the unfused sum rounds the other
        # way.
        gate = torch.tensor([0xC011, 0xBFB6] * 2, dtype=torch.int32)
        grad = torch.tensor([0x8060, 0x8233, 0x0060, 0x0233], dtype=torch.int32)
        gate_TF, grad_TF = (
            x.to(torch.int16).view(torch.bfloat16).cuda().view(4, 1).expand(4, 8)
            for x in (gate, grad)
        )
        gate_up_T2F = torch.stack([gate_TF, torch.ones_like(gate_TF)], 1)
        self._assert_triton_matches_native(gate_up_T2F, grad_TF.contiguous())

    def test_triton_any_tokens_and_hidden_dim(self):
        # Partial row blocks (1 token included), hidden dims no model uses:
        # F / 2 with a small power-of-two factor or odd (narrow programs),
        # odd F (padded to F + 1), and up to 256 words per row.
        for hidden_dim in (1, 2, 6, 10, 130, 1000, 2050, 3, 129):
            for num_tokens in (1, 3, 129, 1029):
                with self.subTest(hidden_dim=hidden_dim, num_tokens=num_tokens):
                    primals, tangents = self.make_inputs(
                        (num_tokens, {"F": hidden_dim})
                    )
                    self._assert_triton_matches_native(primals[0], tangents[0])

    def test_triton_misaligned_and_strided(self):
        # gate_up_T2F one element into its storage (off the int32 words'
        # 4-byte boundary: copied first) and output gradients that aren't
        # contiguous.
        (gate_up_T2F,), (grad_TF,) = self.make_inputs((129, {"F": 768}))
        shifted = torch.empty(
            gate_up_T2F.numel() + 1, dtype=gate_up_T2F.dtype, device="cuda"
        )
        shifted = shifted[1:].view(gate_up_T2F.shape).copy_(gate_up_T2F.detach())
        transposed = grad_TF.t().contiguous().t()
        expanded = grad_TF[:1].expand_as(grad_TF)
        for name, x, grad in [
            ("misaligned", shifted, grad_TF),
            ("transposed tangent", gate_up_T2F, transposed),
            ("expanded tangent", gate_up_T2F, expanded),
        ]:
            with self.subTest(name=name):
                self._assert_triton_matches_native(x, grad)

    def test_triton_saves_only_the_input(self):
        # The backward recomputes the activation: only gate_up_T2F stays
        # alive for it, not the output.
        (gate_up_T2F,), _ = self.make_inputs((64, {"F": 512}))
        out = op.swiglu(gate_up_T2F, backend="triton")
        (saved,) = out.grad_fn.saved_tensors
        self.assertEqual(saved.data_ptr(), gate_up_T2F.data_ptr())

    def test_triton_opcheck(self):
        for case in [(64, {"F": 512}), (7, {"F": 3})]:
            with self.subTest(case=case):
                (gate_up_T2F,), tangents = self.make_inputs(case)
                for fn, args in [
                    (triton_op._OP.forward_op, ([gate_up_T2F.detach()],)),
                    (triton_op._OP.backward_op, ([gate_up_T2F.detach()], [], tangents)),
                ]:
                    torch.library.opcheck(
                        fn, args, test_utils=("test_schema", "test_faketensor")
                    )

    def test_silu_backward_fma(self):
        # ATen's SiLU backward contracts 1 + g * (1 - sigmoid(g)) into an fma
        # (nvcc): at these gates and subnormal gradients of the SiLU (here the
        # output gradient, with up = 1), the only (gradient, gate) bf16 pairs
        # where it matters, the unfused sum rounds the other way. Each backend
        # that claims bitwise matches native there, at every model's hidden
        # dim (one inductor_triton specialization each) and one no model uses.
        backends = [b for b in self._backends("is_bitwise") if b != "native"]
        gate = torch.tensor([0xC011, 0xBFB6] * 2, dtype=torch.int32)
        grad = torch.tensor([0x8060, 0x8233, 0x0060, 0x0233], dtype=torch.int32)
        gate_T1, grad_T1 = (
            x.to(torch.int16).view(torch.bfloat16).cuda().view(4, 1)
            for x in (gate, grad)
        )
        for hidden_dim in sorted({d["F"] for d in op.MODEL_DIMS.values()} | {8}):
            gate_TF = gate_T1.expand(4, hidden_dim)
            gate_up_T2F = torch.stack([gate_TF, torch.ones_like(gate_TF)], 1)
            primals = [gate_up_T2F.requires_grad_(True)]
            tangents = [grad_T1.expand(4, hidden_dim).contiguous()]
            want = forward_backward(self.NATIVE, primals, tangents)
            for backend in backends:
                with self.subTest(hidden_dim=hidden_dim, backend=backend):
                    self.assert_bitwise(
                        forward_backward(self._op, primals, tangents, backend=backend),
                        want,
                    )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. Each specialization indexes with int64 and
        # guards no size at 2**31, so it runs past 2**31 elements, up to 1M
        # tokens: a model's hidden dim runs its own, any other runs "bf16".
        kw = dict(device="meta", dtype=torch.bfloat16)
        num_tokens = 2**31 // (2 * 8192)
        for shape, spec in [
            ((num_tokens - 1, 2, 8192), "bf16_f8192"),
            ((num_tokens, 2, 8192), "bf16_f8192"),
            ((2**20, 2, 53248), "bf16_f53248"),
            ((2**20, 2, 8000), "bf16"),
        ]:
            self.assertEqual(REGION.specialization([torch.empty(shape, **kw)]), spec)


if __name__ == "__main__":
    unittest.main()
