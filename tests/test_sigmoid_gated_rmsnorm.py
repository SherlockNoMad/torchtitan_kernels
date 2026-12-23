# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.sigmoid_gated_rmsnorm``."""

import inspect
import types
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import sigmoid_gated_rmsnorm as op

# (num_tokens, dims): every model's dims at a few token counts.
CASES = [(t, dims) for dims in op.MODEL_DIMS.values() for t in (256, 129, 2)]


class TestSigmoidGatedRMSNorm(OpContract, unittest.TestCase):
    OP = staticmethod(op.sigmoid_gated_rmsnorm)
    NATIVE = staticmethod(op.native_sigmoid_gated_rmsnorm)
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
        return {"eps": 1e-5}  # KDA's output_norm in every Kimi K3 flavor

    def unsupported_inputs(self, backend):
        return []  # the triton backend runs native on inputs its kernels don't take

    def test_triton_falls_back_to_native(self):
        # The model shapes run the kernels; inputs they don't take run native,
        # through the triton backend too.
        (x_THV, gate_THV, weight_V), (grad_THV,) = self.make_inputs(CASES[0])
        native = op.native_sigmoid_gated_rmsnorm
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
            ("fp16 weight", [x_THV, gate_THV, weight_V.half()], [grad_THV], True),
            (
                "x [H, T, V] in memory",
                [x_THV.transpose(0, 1).contiguous().transpose(0, 1), gate_THV, weight_V],
                [grad_THV],
                True,
            ),
        ]:
            with self.subTest(name), mock.patch.object(
                op, "native_sigmoid_gated_rmsnorm", wraps=native
            ) as spy:
                got = forward_backward(
                    self._op, primals, tangents, backend="triton", **kw
                )
                self.assertEqual(spy.called, uses_native)
                self.assert_bitwise(
                    got, forward_backward(native, primals, tangents, **kw)
                )

    def test_triton_every_gate_and_tail_rows(self):
        # The kernels take a fast path for a thread's gates when every |g| <
        # 87 and libdevice's expf and div.rn otherwise. Every bf16 gate,
        # shuffled so calls mix both and in order so whole calls take the
        # fast path, plus rows that don't fill the last 8-row tile, forward
        # and backward bitwise with native, with a bf16 and an fp32 weight.
        torch.manual_seed(0)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        every = (
            torch.arange(65536, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
            .cuda()
        )
        shuffled = every[torch.randperm(65536, device="cuda")]
        for name, gate_THV in [
            ("shuffled", shuffled.view(64, 8, 128)),
            ("in order", every.view(128, 4, 128)),
            ("tail rows", 4 * torch.randn(7, 5, 128, **kw)),
        ]:
            x_THV = torch.randn(gate_THV.shape, **kw)
            grad_THV = torch.randn(gate_THV.shape, **kw)
            for wdtype in (torch.bfloat16, torch.float32):
                weight_V = (1.0 + 0.1 * torch.randn(128, device="cuda")).to(wdtype)
                primals = [
                    t.clone().requires_grad_(True) for t in (x_THV, gate_THV, weight_V)
                ]
                with self.subTest(name, weight=wdtype):
                    got = forward_backward(
                        self._op, primals, [grad_THV], backend="triton", eps=1e-5
                    )
                    want = forward_backward(
                        op.native_sigmoid_gated_rmsnorm, primals, [grad_THV], eps=1e-5
                    )
                    self.assert_bitwise(got, want)

    def test_triton_every_forward_launch(self):
        # The forward's launch depends on the row count (warps, where the
        # sigmoid runs, the loads' eviction hint). Each launch it takes for a
        # bf16 weight, forced on every bf16 gate and on rows that don't fill
        # the last tile, forward and backward bitwise with native.
        from torchtitan_kernels.kernels.triton.sigmoid_gated_rmsnorm import (
            kernels,
        )

        launches = {kernels._forward_config(n, True) for n in (1, 2**12, 2**19, 2**20)}
        self.assertEqual(len(launches), 4)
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
            ("tail rows", 4 * torch.randn(7, 5, 128, **kw)),
        ]:
            x_THV = torch.randn(gate_THV.shape, **kw)
            grad_THV = torch.randn(gate_THV.shape, **kw)
            primals = [t.clone().requires_grad_(True) for t in (x_THV, gate_THV)]
            primals.append(weight_V)
            want = forward_backward(
                op.native_sigmoid_gated_rmsnorm, primals, [grad_THV], eps=1e-5
            )
            for launch in sorted(launches, key=str):
                with self.subTest(name, launch=launch), mock.patch.object(
                    kernels, "_forward_config", return_value=launch
                ):
                    got = forward_backward(
                        self._op, primals, [grad_THV], backend="triton", eps=1e-5
                    )
                    self.assert_bitwise(got, want)

    def test_triton_launch_paths(self):
        # After a kernel's first launch per specialization, the kernels
        # launch as the compiled kernel; a misaligned tensor and a launch
        # hook (a profiler's) take JITFunction's path. Every path, forward
        # and backward, bitwise with native.
        from triton import knobs

        (x_THV, gate_THV, weight_V), (grad_THV,) = self.make_inputs(CASES[0])

        def misaligned(t, offset):
            # the same values offset elements (2 bytes each) past a 16-byte
            # boundary
            flat = torch.empty(t.numel() + offset, device=t.device, dtype=t.dtype)
            out = flat[offset:].view(t.shape)
            out.copy_(t.detach())
            return out.requires_grad_(t.requires_grad)

        launches = []

        def hook(metadata):
            launches.append(metadata)

        cases = [
            ("first", [x_THV, gate_THV, weight_V], [grad_THV], False),
            ("compiled", [x_THV, gate_THV, weight_V], [grad_THV], False),
        ]
        # 4-byte aligned: JITFunction's path; 2 bytes: copied first (the
        # kernels load bf16 pairs as int32)
        for offset in (2, 1):
            primals = [misaligned(x_THV, offset), misaligned(gate_THV, offset)]
            primals.append(misaligned(weight_V, offset))
            tangents = [misaligned(grad_THV, offset)]
            cases.append((f"{2 * offset}-byte aligned", primals, tangents, False))
        cases.append(("hooked", [x_THV, gate_THV, weight_V], [grad_THV], True))
        for name, primals, tangents, hooked in cases:
            with self.subTest(name):
                if hooked:
                    knobs.runtime.launch_enter_hook.add(hook)
                try:
                    got = forward_backward(
                        self._op, primals, tangents, backend="triton", eps=1e-5
                    )
                finally:
                    knobs.runtime.launch_enter_hook.remove(hook)
                want = forward_backward(
                    op.native_sigmoid_gated_rmsnorm, primals, tangents, eps=1e-5
                )
                self.assert_bitwise(got, want)
        # the forward, the backward and the weight gradient's sum
        self.assertEqual(len(launches), 3)

    def torchtitan_reference(self):
        from torchtitan.models.common.activation import Sigmoid
        from torchtitan.models.common.norm import GatedRMSNorm

        forward = inspect.unwrap(GatedRMSNorm.forward)

        def reference(x_THV, gate_THV, weight_V, *, eps):
            with torch.device("cuda"):
                norm = GatedRMSNorm.Config(
                    dim=x_THV.shape[-1], eps=eps, activation_fn=Sigmoid.Config()
                ).build()
            norm.forward = types.MethodType(forward, norm)
            return torch.func.functional_call(
                norm, {"weight": weight_V}, (x_THV, gate_THV)
            )

        return reference


if __name__ == "__main__":
    unittest.main()
