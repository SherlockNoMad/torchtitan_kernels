# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.attn_output_gate``.

The numerics tests check what ``get_numerics`` declares for each backend; a
claim a backend doesn't make is skipped. ``is_bitwise`` is against the native
backend, which in turn must reproduce torchtitan's function.
"""

import importlib.util
import inspect
import unittest
from unittest import mock

import torch

from torchtitan_kernels.interfaces.attn_output_gate import (
    attn_output_gate,
    Backend,
    get_numerics,
    native_attn_output_gate,
)
from torchtitan_kernels.kernels.inductor_triton.attn_output_gate import recipe, REGION

HAS_TORCHTITAN = importlib.util.find_spec("torchtitan") is not None
INDUCTOR_TRITON = Backend.INDUCTOR_TRITON.value
KERNEL = "torchtitan_kernels.interfaces.attn_output_gate.attn_output_gate"


def _forward_backward(fn, primals, tangent, **kwargs):
    # detach, not clone: a clone of the strided gate view is contiguous.
    primals = [p.detach().requires_grad_(True) for p in primals]
    out = fn(*primals, **kwargs)
    return [out.detach(), *torch.autograd.grad(out, primals, tangent)]


def _inputs(spec, *, num_tokens=None, seed=0):
    torch.manual_seed(seed)
    kwargs = dict(recipe.SPECIALIZATIONS[spec])
    if num_tokens is not None:
        kwargs["num_tokens"] = num_tokens
    primals = recipe.make_primals(**kwargs)
    out_THV = primals[0]
    tangent = torch.randn(
        out_THV.shape[0], out_THV.shape[1] * out_THV.shape[2], device="cuda"
    ).to(out_THV.dtype)
    return primals, tangent


class TestAttnOutputGate(unittest.TestCase):
    def assert_bitwise(self, got, want):
        for g, w in zip(got, want, strict=True):
            mismatched = (g != w).float().mean().item()
            self.assertTrue(torch.equal(g, w), f"{mismatched:.2e} of elements differ")

    @unittest.skipUnless(get_numerics(INDUCTOR_TRITON).is_bitwise, "not declared")
    def test_inductor_triton_bitwise_with_native(self):
        # The token dim is symbolic: one specialization covers every count.
        for spec in recipe.SPECIALIZATIONS:
            for num_tokens in (2, 3, 129, 1000, 2048, 5000):
                with self.subTest(spec=spec, num_tokens=num_tokens):
                    primals, tangent = _inputs(spec, num_tokens=num_tokens)
                    self.assertEqual(REGION.specialization(primals), spec)
                    self.assert_bitwise(
                        _forward_backward(attn_output_gate, primals, tangent),
                        _forward_backward(native_attn_output_gate, primals, tangent),
                    )

    @unittest.skipUnless(get_numerics(INDUCTOR_TRITON).is_bitwise, "not declared")
    def test_inductor_triton_contiguous_gate(self):
        # The gate's head stride is symbolic too, so a contiguous gate (as from
        # a separate gate projection) runs the same specialization.
        primals, tangent = _inputs("h4_v64_bf16")
        primals = [primals[0], primals[1].contiguous()]
        self.assertEqual(REGION.specialization(primals), "h4_v64_bf16")
        self.assert_bitwise(
            _forward_backward(attn_output_gate, primals, tangent),
            _forward_backward(native_attn_output_gate, primals, tangent),
        )

    def test_deterministic(self):
        primals, tangent = _inputs("h16_v256_bf16")
        for backend in Backend:
            if not get_numerics(backend.value).is_deterministic:
                continue
            with self.subTest(backend=backend.value):
                self.assert_bitwise(
                    _forward_backward(
                        attn_output_gate, primals, tangent, backend=backend.value
                    ),
                    _forward_backward(
                        attn_output_gate, primals, tangent, backend=backend.value
                    ),
                )

    def test_batch_invariant(self):
        # The first 1000 tokens give the same output and gradients whether
        # they run alone or in a 4096-token batch.
        primals, tangent = _inputs("h16_v256_bf16")
        for backend in Backend:
            if not get_numerics(backend.value).is_batch_invariant:
                continue
            with self.subTest(backend=backend.value):
                batch = _forward_backward(
                    attn_output_gate, primals, tangent, backend=backend.value
                )
                alone = _forward_backward(
                    attn_output_gate,
                    [p[:1000] for p in primals],
                    tangent[:1000],
                    backend=backend.value,
                )
                self.assert_bitwise(alone, [t[:1000] for t in batch])

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_native_matches_torchtitan(self):
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        torchtitan_fn = inspect.unwrap(Qwen35Attention._apply_output_gate)
        for spec in recipe.SPECIALIZATIONS:
            with self.subTest(spec=spec):
                primals, tangent = _inputs(spec, num_tokens=1000)
                self.assert_bitwise(
                    _forward_backward(native_attn_output_gate, primals, tangent),
                    _forward_backward(torchtitan_fn, primals, tangent),
                )

    @unittest.skipUnless(HAS_TORCHTITAN, "torchtitan is not installed")
    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's _apply_output_gate runs the kernel inside
        # override_kernels and its own body outside it. Both give the same
        # bits, so count the op calls.
        from torchtitan.distributed.kernel_override import override_kernels
        from torchtitan.models.qwen3_5.model import Qwen35Attention

        primals, tangent = _inputs("h4_v64_bf16")
        with mock.patch.object(
            REGION, "forward_op", wraps=REGION.forward_op
        ) as forward_op:
            with override_kernels({"qwen3_5_attn_output_gate": KERNEL}):
                got = _forward_backward(
                    Qwen35Attention._apply_output_gate, primals, tangent
                )
            _forward_backward(Qwen35Attention._apply_output_gate, primals, tangent)
        forward_op.assert_called_once()
        self.assert_bitwise(got, _forward_backward(attn_output_gate, primals, tangent))

    def test_inductor_triton_opcheck(self):
        primals, tangent = _inputs("h4_v64_bf16")
        spec = REGION.specialization(primals)
        primals = [p.detach() for p in primals]
        forward_outputs = REGION.forward_op(spec, primals)
        for op, args in [
            (REGION.forward_op, (spec, primals)),
            (REGION.backward_op, (spec, primals, forward_outputs, [tangent])),
        ]:
            torch.library.opcheck(
                op, args, test_utils=("test_schema", "test_faketensor")
            )

    def test_torch_compile_dynamic(self):
        compiled = torch.compile(
            attn_output_gate, fullgraph=True, backend="aot_eager", dynamic=True
        )
        for num_tokens in (1000, 2048):
            with self.subTest(num_tokens=num_tokens):
                primals, tangent = _inputs("h4_v64_bf16", num_tokens=num_tokens)
                self.assert_bitwise(
                    _forward_backward(compiled, primals, tangent),
                    _forward_backward(attn_output_gate, primals, tangent),
                )

    def test_cuda_graph(self):
        primals, tangent = _inputs("h4_v64_bf16")
        static = [p.detach().requires_grad_(True) for p in primals]
        # Warm up (compiles the Triton kernels) on a side stream, then capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _forward_backward(attn_output_gate, static, tangent)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = attn_output_gate(*static)
            grads = torch.autograd.grad(out, static, tangent)
        graph.replay()
        self.assert_bitwise(
            [out, *grads], _forward_backward(attn_output_gate, primals, tangent)
        )

    def test_unsupported_raise(self):
        primals, _ = _inputs("h4_v64_bf16")
        with self.assertRaisesRegex(ValueError, "Unknown backend"):
            attn_output_gate(*primals, backend="triton")

        def assert_no_specialization(primals):
            with self.assertRaisesRegex(ValueError, "No frozen specialization"):
                attn_output_gate(*primals)

        # 8 heads: no specialization.
        assert_no_specialization(
            recipe.make_primals(
                num_tokens=64, num_heads=8, head_dim=64, dtype=torch.bfloat16
            )
        )
        # A head-major out_THV: the kernel reads it as token-major contiguous.
        out_HTV = torch.randn(4, 2048, 64, device="cuda", dtype=torch.bfloat16)
        assert_no_specialization([out_HTV.transpose(0, 1), primals[1]])
        # One token: Inductor compiled the symbolic token count as >= 2.
        primals, _ = _inputs("h4_v64_bf16", num_tokens=1)
        assert_no_specialization(primals)


if __name__ == "__main__":
    unittest.main()
