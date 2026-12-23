# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.situ_glu``."""

import inspect
import unittest
from unittest import mock

import torch
from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import situ_glu as op
from torchtitan_kernels.kernels.inductor_triton.situ_glu import REGION
from torchtitan_kernels.kernels.triton import situ_glu as triton_op
from torchtitan_kernels.kernels.triton.situ_glu import kernels as triton_kernels

# Every flavor's activation config.
BETA = 4.0
LINEAR_BETA = 25.0

# (num_tokens, dims, linear_beta): every model's dims at a few token counts,
# then torchtitan's unbounded up projection (no flavor uses it).
CASES = [
    (t, dims, LINEAR_BETA) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)
] + [(129, {"F": 3072}, None)]


class TestSituGlu(OpContract, unittest.TestCase):
    OP = staticmethod(op.situ_glu)
    NATIVE = staticmethod(op.native_situ_glu)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    REGION = REGION
    CASES = CASES
    # The kernel computes as eager does; default torch.compile doesn't.
    COMPILE_OPTIONS = {"strict_pointwise": True}

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, LINEAR_BETA)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, _ = case
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        # Scaled so that both tanh bounds matter.
        gate_up_T2F = 8 * torch.randn(num_tokens, 2, dims["F"], **kw)
        tangent = torch.randn(num_tokens, dims["F"], **kw)
        return [gate_up_T2F.requires_grad_(True)], [tangent]

    def scalars(self, case):
        _, _, linear_beta = case
        return {"beta": BETA, "linear_beta": linear_beta}

    def unsupported_inputs(self, backend):
        if backend == "triton":
            return []  # the triton backend runs native on calls its kernels don't take
        kw = dict(device="cuda", dtype=torch.bfloat16)
        return [
            [torch.randn(64, 2, 128, **kw).half()],
            [torch.randn(64, 128, 2, **kw).transpose(1, 2)],  # gate and up interleaved
            # Inductor compiles each symbolic size as >= 2.
            [torch.randn(1, 2, 128, **kw)],
        ]

    def test_offsets_ignored(self):
        # Routed experts pass offsets; every backend computes every row.
        primals, tangents = self.make_inputs((256, {"F": 512}, LINEAR_BETA))
        offsets = torch.tensor([100, 200], device="cuda", dtype=torch.int32)
        kw = dict(beta=BETA, linear_beta=LINEAR_BETA)
        for backend in ("native", "inductor_triton", "triton"):
            with self.subTest(backend=backend):
                self.assert_bitwise(
                    forward_backward(
                        op.situ_glu,
                        primals,
                        tangents,
                        offsets=offsets,
                        backend=backend,
                        **kw,
                    ),
                    forward_backward(op.native_situ_glu, primals, tangents, **kw),
                )

    def _assert_triton_matches_native(self, gate_up_T2F, grad_TF, linear_beta):
        primals = [gate_up_T2F.detach().requires_grad_(True)]
        kw = dict(beta=BETA, linear_beta=linear_beta)
        self.assertTrue(triton_kernels.covers(primals[0], **kw))
        self.assert_bitwise(
            forward_backward(self._op, primals, [grad_TF], backend="triton", **kw),
            forward_backward(self.NATIVE, primals, [grad_TF], **kw),
        )

    @staticmethod
    def _every_bf16():
        # Every bf16 bit pattern: signed zeros, subnormals, infinities, NaNs.
        bits = torch.arange(-(2**15), 2**15, dtype=torch.int32, device="cuda")
        return bits.to(torch.int16).view(torch.bfloat16)

    @staticmethod
    def _random_bits(like):
        return torch.randint_like(like, -(2**15), 2**15, dtype=torch.int16).view(
            torch.bfloat16
        )

    def test_triton_every_bf16_value(self):
        # Every bf16 gate, then every bf16 up, in order (a thread's block is
        # consecutive bit patterns: the sigmoid's fast path for nearly every
        # |g| < 87) and shuffled (blocks that mix in the full path's |g| >= 87
        # and NaN), against the other half and output gradients of random
        # bits, of a normal spread, and tiny and huge (subnormal and infinite
        # intermediates), at token counts that run each launch shape, with
        # both scalar sets.
        torch.manual_seed(0)
        every = self._every_bf16()
        hidden_dim = 4096
        for half, order, num_tokens, linear_beta, others in [
            (h, o, t, lb, x)
            for h in (0, 1)
            for o in ("in order", "shuffled")
            for t in (16, 64, 512, 2048)
            for lb in (LINEAR_BETA, None)
            for x in ("random bits", "normal", "tiny", "huge")
            if t in (16, 2048) or (x == "random bits" and lb is not None)
        ]:
            values = every
            if order == "shuffled":
                values = values[torch.randperm(values.numel(), device="cuda")]
            values_TF = values.view(-1, hidden_dim).repeat(num_tokens // 16, 1)
            if others == "random bits":
                other_TF, grad_TF = (self._random_bits(values_TF) for _ in range(2))
            else:
                scale = {"normal": 1.0, "tiny": 1e-36, "huge": 1e36}[others]
                other_TF, grad_TF = (
                    (8 * torch.randn_like(values_TF, dtype=torch.float32) * scale).to(
                        torch.bfloat16
                    )
                    for _ in range(2)
                )
            halves = [values_TF, other_TF] if half == 0 else [other_TF, values_TF]
            with self.subTest(
                every=("gate", "up")[half],
                order=order,
                num_tokens=num_tokens,
                linear_beta=linear_beta,
                others=others,
            ):
                self._assert_triton_matches_native(
                    torch.stack(halves, 1), grad_TF, linear_beta
                )

    def test_triton_fast_path_every_gate(self):
        # The sigmoid's fast path alone (every gate of each block |g| < 87),
        # on every such gate, at each launch shape.
        torch.manual_seed(0)
        every = self._every_bf16()
        fast = every[every.float().abs() < 87]
        hidden_dim = 2048
        fast = fast[torch.randperm(fast.numel(), device="cuda")]
        fast = fast.repeat(-(-(2**17) // fast.numel()))[: 2**17]
        for num_tokens in (64, 256, 2048, 8192):
            gate_TF = fast.view(-1, hidden_dim).repeat(num_tokens // 64, 1)
            up_TF = (8 * torch.randn_like(gate_TF, dtype=torch.float32)).bfloat16()
            grad_TF = torch.randn_like(gate_TF)
            for linear_beta in (LINEAR_BETA, None):
                with self.subTest(num_tokens=num_tokens, linear_beta=linear_beta):
                    self._assert_triton_matches_native(
                        torch.stack([gate_TF, up_TF], 1), grad_TF, linear_beta
                    )

    def test_triton_launch_shapes(self):
        # Calls on each side of every launch shape's size limit (words per
        # call), with full and partial row blocks.
        hidden_dim = 512  # 256 words per row
        limits = {
            limit
            for limit, _, _ in triton_kernels._FORWARD_SHAPES
            + triton_kernels._BACKWARD_SHAPES
        }
        for limit in sorted(limits):
            for num_tokens in (limit // 256, limit // 256 + 1, limit // 256 + 7):
                with self.subTest(num_tokens=num_tokens):
                    primals, tangents = self.make_inputs(
                        (num_tokens, {"F": hidden_dim}, LINEAR_BETA)
                    )
                    self._assert_triton_matches_native(
                        primals[0], tangents[0], LINEAR_BETA
                    )

    def test_triton_any_tokens_and_hidden_dim(self):
        # Partial row blocks (1 token included), hidden dims no model uses:
        # F / 2 with a small power-of-two factor or odd (narrow programs),
        # odd F (padded to F + 1), and up to 256 words per row.
        # 131074: 65537 column blocks of one word, past the grid's y limit.
        for hidden_dim in (1, 2, 6, 10, 130, 1000, 2050, 3, 129, 33793, 131074):
            for num_tokens in (1, 3, 129, 1029):
                for linear_beta in (LINEAR_BETA, None):
                    with self.subTest(
                        hidden_dim=hidden_dim,
                        num_tokens=num_tokens,
                        linear_beta=linear_beta,
                    ):
                        primals, tangents = self.make_inputs(
                            (num_tokens, {"F": hidden_dim}, linear_beta)
                        )
                        self._assert_triton_matches_native(
                            primals[0], tangents[0], linear_beta
                        )

    def test_triton_misaligned_and_strided(self):
        # gate_up_T2F one element into its storage (off the 16-byte boundary:
        # copied first) and output gradients that aren't contiguous.
        (gate_up_T2F,), (grad_TF,) = self.make_inputs((129, {"F": 768}, LINEAR_BETA))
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
                self._assert_triton_matches_native(x, grad, LINEAR_BETA)

    def test_triton_falls_back_to_native(self):
        # Every model's case and the unbounded up projection run the kernels;
        # other dtypes, layouts and scalars run native, through the triton
        # backend too.
        native = op.native_situ_glu
        (gate_up_T2F,), (grad_TF,) = self.make_inputs((64, {"F": 128}, LINEAR_BETA))
        gate_up_2TF = gate_up_T2F.detach().transpose(0, 1).contiguous()
        cases = [
            (
                f"F = {dims['F']}",
                self.make_inputs((129, dims, LINEAR_BETA)),
                LINEAR_BETA,
                BETA,
                False,
            )
            for dims in op.MODEL_DIMS.values()
        ] + [
            ("unbounded up", ([gate_up_T2F], [grad_TF]), None, BETA, False),
            ("one token", self.make_inputs((1, {"F": 128}, None)), None, BETA, False),
            (
                "fp16",
                ([gate_up_T2F.detach().half().requires_grad_()], [grad_TF.half()]),
                LINEAR_BETA,
                BETA,
                True,
            ),
            (
                "gate and up not interleaved by token",
                ([gate_up_2TF.transpose(0, 1).requires_grad_()], [grad_TF]),
                LINEAR_BETA,
                BETA,
                True,
            ),
            ("beta = 2", ([gate_up_T2F], [grad_TF]), LINEAR_BETA, 2.0, True),
            ("int beta", ([gate_up_T2F], [grad_TF]), LINEAR_BETA, 4, True),
            ("linear_beta = 10", ([gate_up_T2F], [grad_TF]), 10.0, BETA, True),
        ]
        for name, (primals, tangents), linear_beta, beta, uses_native in cases:
            kw = dict(beta=beta, linear_beta=linear_beta)
            with (
                self.subTest(name),
                mock.patch.object(op, "native_situ_glu", wraps=native) as spy,
            ):
                self.assertEqual(triton_kernels.covers(*primals, **kw), not uses_native)
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_saves_only_the_input(self):
        # The backward recomputes the activation: only gate_up_T2F stays
        # alive for it, not the output.
        (gate_up_T2F,), _ = self.make_inputs((64, {"F": 512}, LINEAR_BETA))
        out = op.situ_glu(
            gate_up_T2F, beta=BETA, linear_beta=LINEAR_BETA, backend="triton"
        )
        (saved,) = out.grad_fn.saved_tensors
        self.assertEqual(saved.data_ptr(), gate_up_T2F.data_ptr())

    def test_triton_raises_for_unsupported_inputs(self):
        # The triton package's own entry point raises where the interface
        # falls back to native.
        (gate_up_T2F,), _ = self.make_inputs((64, {"F": 128}, LINEAR_BETA))
        for x, kw in [
            (gate_up_T2F.half(), dict(beta=BETA, linear_beta=LINEAR_BETA)),
            (gate_up_T2F, dict(beta=2.0, linear_beta=LINEAR_BETA)),
        ]:
            with self.assertRaises(ValueError):
                triton_op.situ_glu(x, **kw)

    def test_triton_opcheck(self):
        for case in [(64, {"F": 512}, LINEAR_BETA), (7, {"F": 3}, None)]:
            with self.subTest(case=case):
                (gate_up_T2F,), tangents = self.make_inputs(case)
                kw = dict(linear_beta=case[2])
                for fn, args in [
                    (triton_op._OP.forward_op, ([gate_up_T2F.detach()],)),
                    (triton_op._OP.backward_op, ([gate_up_T2F.detach()], [], tangents)),
                ]:
                    torch.library.opcheck(
                        fn,
                        args,
                        kw,
                        test_utils=("test_schema", "test_faketensor"),
                    )

    def test_int64_indexing(self):
        # Shapes only: meta tensors. At 1M tokens every model's output reaches
        # 2^31 elements; the specialization indexes with int64 and runs it.
        for dims in op.MODEL_DIMS.values():
            gate_up_T2F = torch.empty(2**20, 2, dims["F"], device="meta")
            with self.subTest(dims=dims):
                spec = REGION.specialization(
                    [gate_up_T2F.bfloat16()], beta=BETA, linear_beta=LINEAR_BETA
                )
                self.assertEqual(spec, "bf16")

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import SiTUGLU

        call = inspect.unwrap(SiTUGLU.__call__)

        def reference(gate_up_T2F, *, beta, linear_beta):
            activation = SiTUGLU.Config(beta=beta, linear_beta=linear_beta).build()
            return call(activation, gate_up_T2F)

        return reference


if __name__ == "__main__":
    unittest.main()
