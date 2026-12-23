# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.input_dtype_sigmoid_gated_rmsnorm``."""

import inspect
import types
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import input_dtype_sigmoid_gated_rmsnorm as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestInputDtypeSigmoidGatedRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.input_dtype_sigmoid_gated_rmsnorm)
    NATIVE = staticmethod(op.native_input_dtype_sigmoid_gated_rmsnorm)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (2,)  # weight_V

    def make_inputs(self, case, seed=0):
        num_tokens, dims = case
        shape = (num_tokens, dims["H"], dims["V"])
        torch.manual_seed(seed)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        x_THV = torch.randn(shape, **kw).requires_grad_(True)
        gate_THV = torch.randn(shape, **kw).requires_grad_(True)
        # FSDP mixed precision hands the fp32 weight to forward in bf16.
        weight_V = (1.0 + 0.1 * torch.randn(dims["V"], **kw)).requires_grad_(True)
        return [x_THV, gate_THV, weight_V], [torch.randn(shape, **kw)]

    def scalars(self, case):
        return {
            "eps": 1e-6
        }  # GatedDeltaNet's norm in every Flash Next and Qwen4 flavor

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too.
        (x_THV, gate_THV, weight_V), (grad_THV,) = self.make_inputs(CASES[0])
        native = op.native_input_dtype_sigmoid_gated_rmsnorm
        kw = self.scalars(CASES[0])
        for name, primals, tangents, uses_native in [
            ("model case", [x_THV, gate_THV, weight_V], [grad_THV], False),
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
            ("fp32 weight", [x_THV, gate_THV, weight_V.float()], [grad_THV], True),
            (
                "x [H, T, V] in memory",
                [x_THV.transpose(0, 1).contiguous().transpose(0, 1), gate_THV, weight_V],
                [grad_THV],
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_input_dtype_sigmoid_gated_rmsnorm", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_misaligned(self):
        # Contiguous tensors 2 and 4 bytes past a 16-byte boundary (a storage
        # offset of 1 or 2 elements), forward and backward bitwise with
        # native: the forward loads bf16 pairs as int32, so a 2-byte offset
        # is copied first (it faulted the kernel before).
        (x_THV, gate_THV, weight_V), (grad_THV,) = self.make_inputs(CASES[0])
        kw = self.scalars(CASES[0])

        def misaligned(t, offset):
            flat = torch.empty(t.numel() + offset, device=t.device, dtype=t.dtype)
            out = flat[offset:].view(t.shape)
            out.copy_(t.detach())
            return out.requires_grad_(t.requires_grad)

        for offset in (1, 2):
            primals = [misaligned(t, offset) for t in (x_THV, gate_THV, weight_V)]
            tangents = [misaligned(grad_THV, offset)]
            with self.subTest(offset=offset):
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                want = forward_backward(
                    op.native_input_dtype_sigmoid_gated_rmsnorm, primals, tangents, **kw
                )
                self.assert_bitwise(got, want)

    def test_triton_every_launch(self):
        # The forward's launch depends on the row count (warps, where the
        # sigmoid runs, the loads' eviction hint), and so does the backward's
        # (one tile of 16 rows an iteration or two of 8, registers). Each
        # launch, forced on every bf16 gate and on rows that don't fill the
        # last tile, forward and backward bitwise with native.
        from torchtitan_kernels.kernels.triton.input_dtype_sigmoid_gated_rmsnorm import (
            kernels,
        )

        forwards = {kernels._forward_config(n) for n in (1, 2**12, 2**19, 2**20)}
        backwards = {kernels._backward_config(n) for n in (64, 2**20)}
        self.assertEqual((len(forwards), len(backwards)), (4, 2))
        torch.manual_seed(0)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        every = (
            torch.arange(65536, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
            .cuda()
        )
        weight_V = (1.0 + 0.1 * torch.randn(128, **kw)).requires_grad_(True)
        shuffled = every[torch.randperm(65536, device="cuda")]
        for name, gate_THV in [
            ("every gate", shuffled.view(64, 8, 128)),
            ("tail rows", 4 * torch.randn(77, 5, 128, **kw)),
        ]:
            x_THV = torch.randn(gate_THV.shape, **kw)
            grad_THV = torch.randn(gate_THV.shape, **kw)
            primals = [t.clone().requires_grad_(True) for t in (x_THV, gate_THV)]
            primals.append(weight_V)
            want = forward_backward(
                op.native_input_dtype_sigmoid_gated_rmsnorm,
                primals,
                [grad_THV],
                eps=1e-6,
            )
            for fwd, bwd in zip(sorted(forwards, key=str), [*backwards, *backwards]):
                with self.subTest(name, forward=fwd, backward=bwd), mock.patch.object(
                    kernels, "_forward_config", return_value=fwd
                ), mock.patch.object(kernels, "_backward_config", return_value=bwd):
                    got = forward_backward(
                        self._op, primals, [grad_THV], backend="triton", eps=1e-6
                    )
                    self.assert_bitwise(got, want)

    def test_triton_weight_grad_blocks(self):
        # ATen's weight-gradient sum takes a block per 1024 rows once that is
        # more than 16 blocks per SM (past 2.5M rows on GB300), and past 2**23
        # rows it splits the rows in halves: bitwise with native at 64k tokens
        # (3072 blocks) and at 180k tokens (two halves of 4.3M rows), H = 48.
        if torch.cuda.mem_get_info()[0] < 40 * 2**30:
            self.skipTest("needs 40 GiB of free GPU memory")
        for num_tokens in (65536, 180000):
            case = (num_tokens, {"H": 48, "V": 128})
            primals, tangents = self.make_inputs(case)
            kw = self.scalars(case)
            with self.subTest(num_tokens=num_tokens):
                self.assert_bitwise(
                    forward_backward(
                        self._op, primals, tangents, backend="triton", **kw
                    ),
                    forward_backward(
                        op.native_input_dtype_sigmoid_gated_rmsnorm,
                        primals,
                        tangents,
                        **kw,
                    ),
                )
                del primals, tangents
                torch.cuda.empty_cache()

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import Sigmoid
        from torchtitan.models.qwen3_8_flash_next.norm import InputDtypeGatedRMSNorm

        forward = inspect.unwrap(InputDtypeGatedRMSNorm.forward)

        def reference(x_THV, gate_THV, weight_V, *, eps):
            with torch.device("cuda"):
                norm = InputDtypeGatedRMSNorm.Config(
                    dim=x_THV.shape[-1], eps=eps, activation_fn=Sigmoid.Config()
                ).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(
                norm, {"weight": weight_V}, (x_THV, gate_THV)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
