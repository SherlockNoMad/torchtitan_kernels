# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contract tests for ``torchtitan_kernels.gpu.swiglu``.

The kernel is frozen from torchtitan's ``fused_binary_activation``
``local_compile`` region, so its reference is that region compiled on the same
inputs: outputs and gradients must match bitwise.
"""

import unittest
from unittest import mock

import torch

from torchtitan.distributed.kernel_override import override_kernels
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.activation import LimitedSwiGLU, SwiGLU

from torchtitan_kernels.gpu import swiglu
from torchtitan_kernels.gpu.swiglu import dump


def _forward_backward(fn, primals, tangents):
    primals = [p.detach().clone().requires_grad_(True) for p in primals]
    outputs = fn(primals)
    grads = torch.autograd.grad(outputs, primals, tangents)
    return [o.detach() for o in outputs], list(grads)


def _kernel(primals):
    return (swiglu.swiglu(SwiGLU(SwiGLU.Config()), *primals),)


class TestSwiGLU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compile each specialization static, as the dump tool and a
        # fixed-shape training run do.
        torch._dynamo.config.automatic_dynamic_shapes = False
        LocalCompileConfig(regions=[dump.LOCAL_COMPILE_REGION]).apply()

    def _inputs(self, spec, seed=0):
        torch.manual_seed(seed)
        primals = dump.make_primals(**dump.SPECIALIZATIONS[spec])
        tangents = [
            torch.randn(p.shape[0], p.shape[-1], device="cuda", dtype=p.dtype)
            for p in primals
        ]
        return primals, tangents

    def assert_bitwise(self, got, want):
        for g, w in zip(got, want, strict=True):
            self.assertTrue(
                torch.equal(g, w), f"max diff {(g.float() - w.float()).abs().max()}"
            )

    def test_bitwise_matches_local_compile(self):
        for spec in dump.SPECIALIZATIONS:
            with self.subTest(spec=spec):
                primals, tangents = self._inputs(spec)
                want = _forward_backward(dump.call_region, primals, tangents)
                got = _forward_backward(_kernel, primals, tangents)
                self.assert_bitwise(got[0] + got[1], want[0] + want[1])

    def test_deterministic_reruns(self):
        primals, tangents = self._inputs("t16384_f768_bf16")
        first = _forward_backward(_kernel, primals, tangents)
        second = _forward_backward(_kernel, primals, tangents)
        self.assert_bitwise(first[0] + first[1], second[0] + second[1])

    def test_batch_invariant(self):
        # The first 8192 tokens give the same outputs and gradients whether
        # they run alone or in a 16384-token batch.
        primals, tangents = self._inputs("t16384_f768_bf16")
        out, grads = _forward_backward(_kernel, primals, tangents)
        half_out, half_grads = _forward_backward(
            _kernel,
            [p[:8192].contiguous() for p in primals],
            [t[:8192].contiguous() for t in tangents],
        )
        self.assert_bitwise(half_out + half_grads, [out[0][:8192], grads[0][:8192]])

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's SwiGLU runs the kernel inside override_kernels. The
        # compiled region gives the same bits, so count the kernel's op calls.
        primals, tangents = self._inputs("t8192_f768_bf16")
        act = SwiGLU(SwiGLU.Config())
        with mock.patch.object(
            swiglu.REGION, "forward_op", wraps=swiglu.REGION.forward_op
        ) as forward_op:
            with override_kernels(
                {dump.KERNEL_OVERRIDE: "torchtitan_kernels.gpu.swiglu.swiglu"}
            ):
                got = _forward_backward(lambda p: (act(*p),), primals, tangents)
            _forward_backward(lambda p: (act(*p),), primals, tangents)
        forward_op.assert_called_once()
        want = _forward_backward(_kernel, primals, tangents)
        self.assert_bitwise(got[0] + got[1], want[0] + want[1])

    def test_opcheck(self):
        primals, tangents = self._inputs("t8192_f768_bf16")
        spec = swiglu.REGION.specialization(primals)
        primals = [p.detach() for p in primals]
        forward_outputs = swiglu.REGION.forward_op(spec, primals)
        for op, args in [
            (swiglu.REGION.forward_op, (spec, primals)),
            (swiglu.REGION.backward_op, (spec, primals, forward_outputs, tangents)),
        ]:
            torch.library.opcheck(
                op, args, test_utils=("test_schema", "test_faketensor")
            )

    def test_torch_compile(self):
        primals, tangents = self._inputs("t8192_f768_bf16")
        compiled = torch.compile(_kernel, fullgraph=True, backend="aot_eager")
        got = _forward_backward(compiled, primals, tangents)
        want = _forward_backward(_kernel, primals, tangents)
        self.assert_bitwise(got[0] + got[1], want[0] + want[1])

    def test_cuda_graph(self):
        primals, tangents = self._inputs("t8192_f768_bf16")
        static_in = primals[0].detach().clone().requires_grad_(True)
        # Warm up (compiles the Triton kernels) on a side stream, then capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _forward_backward(_kernel, [static_in], tangents)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            (out,) = _kernel([static_in])
            (grad,) = torch.autograd.grad(out, static_in, tangents)
        graph.replay()
        want = _forward_backward(_kernel, primals, tangents)
        self.assert_bitwise([out, grad], want[0] + want[1])

    def test_unsupported_inputs_raise(self):
        with self.assertRaisesRegex(ValueError, "No frozen specialization"):
            _kernel([torch.randn(100, 2, 768, device="cuda", dtype=torch.bfloat16)])
        # LimitedSwiGLU shares the override point but computes another function.
        limited = LimitedSwiGLU(LimitedSwiGLU.Config(limit=7.0))
        primals, _ = self._inputs("t8192_f768_bf16")
        with self.assertRaisesRegex(ValueError, "implements SwiGLU"):
            swiglu.swiglu(limited, *primals)


if __name__ == "__main__":
    unittest.main()
