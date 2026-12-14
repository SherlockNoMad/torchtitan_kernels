# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contract tests for ``torchtitan_kernels.gpu.inductor.swiglu``.

The numerics tests check the three properties ``swiglu.NUMERICS`` declares;
each is skipped if the kernel doesn't declare it. The eager reference is the
overridden torchtitan function (``BinaryActivationFn.__call__`` for SwiGLU) run
without ``torch.compile``.
"""

import unittest
from unittest import mock

import torch

from torchtitan.distributed.kernel_override import override_kernels
from torchtitan.models.common.activation import LimitedSwiGLU, SwiGLU

from torchtitan_kernels.gpu.inductor import swiglu
from torchtitan_kernels.gpu.inductor.swiglu import dump


def _forward_backward(fn, primals, tangents):
    primals = [p.detach().clone().requires_grad_(True) for p in primals]
    outputs = fn(primals)
    grads = torch.autograd.grad(outputs, primals, tangents)
    return [o.detach() for o in outputs] + list(grads)


def _kernel(primals):
    return (swiglu.swiglu(SwiGLU(SwiGLU.Config()), *primals),)


class TestSwiGLU(unittest.TestCase):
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
            mismatched = (g != w).float().mean().item()
            self.assertTrue(torch.equal(g, w), f"{mismatched:.2e} of elements differ")

    @unittest.skipUnless(swiglu.NUMERICS.is_bitwise, "not declared")
    def test_bitwise_with_eager(self):
        for spec in dump.SPECIALIZATIONS:
            with self.subTest(spec=spec):
                primals, tangents = self._inputs(spec)
                self.assert_bitwise(
                    _forward_backward(_kernel, primals, tangents),
                    _forward_backward(dump.call_eager, primals, tangents),
                )

    @unittest.skipUnless(swiglu.NUMERICS.is_deterministic, "not declared")
    def test_deterministic(self):
        primals, tangents = self._inputs("t16384_f768_bf16")
        self.assert_bitwise(
            _forward_backward(_kernel, primals, tangents),
            _forward_backward(_kernel, primals, tangents),
        )

    @unittest.skipUnless(swiglu.NUMERICS.is_batch_invariant, "not declared")
    def test_batch_invariant(self):
        # The first 8192 tokens give the same outputs and gradients whether
        # they run alone or in a 16384-token batch.
        primals, tangents = self._inputs("t16384_f768_bf16")
        out, grad = _forward_backward(_kernel, primals, tangents)
        self.assert_bitwise(
            _forward_backward(
                _kernel,
                [p[:8192].contiguous() for p in primals],
                [t[:8192].contiguous() for t in tangents],
            ),
            [out[:8192], grad[:8192]],
        )

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's SwiGLU runs the kernel inside override_kernels, and the
        # reference outside it. Both give the same bits, so count the op calls.
        primals, tangents = self._inputs("t8192_f768_bf16")
        act = SwiGLU(SwiGLU.Config())
        with mock.patch.object(
            swiglu.REGION, "forward_op", wraps=swiglu.REGION.forward_op
        ) as forward_op:
            with override_kernels(
                {dump.KERNEL_OVERRIDE: "torchtitan_kernels.gpu.inductor.swiglu.swiglu"}
            ):
                got = _forward_backward(lambda p: (act(*p),), primals, tangents)
            _forward_backward(lambda p: (act(*p),), primals, tangents)
        forward_op.assert_called_once()
        self.assert_bitwise(got, _forward_backward(_kernel, primals, tangents))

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
        self.assert_bitwise(
            _forward_backward(compiled, primals, tangents),
            _forward_backward(_kernel, primals, tangents),
        )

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
        self.assert_bitwise([out, grad], _forward_backward(_kernel, primals, tangents))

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
