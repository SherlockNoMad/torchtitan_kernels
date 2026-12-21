# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/e2e_fallbacks.py: counting the calls of a bound kernel that
ran native's code, and collect.py's summary of them. CPU only: fake CUDA
tensors, nothing launches."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

import collect  # noqa: E402
import e2e_fallbacks  # noqa: E402
import e2e_kernels  # noqa: E402
from torchtitan_kernels.interfaces import (  # noqa: E402
    offset_rmsnorm as norm,
    residual_sum_and_offset_rmsnorm as residual_norm,
)
from torchtitan_kernels.kernels.triton import shared_expert_gate as gate  # noqa: E402

_BOUND = {"offset_rmsnorm": "e2e_bound.offset_rmsnorm__triton"}


def _norm_inputs(num_rows):
    """offset_rmsnorm's inputs: its triton kernels take 16 rows or more."""
    x = torch.randn(num_rows, 1024, device="cuda", dtype=torch.bfloat16)
    return x, torch.randn(1024, device="cuda", dtype=torch.bfloat16)


class TestFallbacks(unittest.TestCase):
    def _install(self, kernels=_BOUND, strict=False):
        fallbacks = e2e_fallbacks.install(kernels, strict=strict)
        self.addCleanup(fallbacks.uninstall)
        return fallbacks

    def test_counts_the_dispatchers_fallback_with_its_signature(self):
        fallbacks = self._install()
        self.assertEqual(fallbacks.hooked, {"offset_rmsnorm": "triton"})
        with FakeTensorMode():
            x, w = _norm_inputs(8)
            fallbacks.step = 2
            norm.offset_rmsnorm(x, w, eps=1e-6, backend="triton")
            norm.offset_rmsnorm(x, w, eps=1e-6, backend="triton")
            norm.offset_rmsnorm(x[:, :512], w[:512], eps=1e-6, backend="triton")
        self.assertEqual(fallbacks.native, {"offset_rmsnorm": 3})
        self.assertEqual(
            fallbacks.signatures(),
            {
                "offset_rmsnorm": [
                    {
                        "kind": "native",
                        "calls": 2,
                        "first_step": 2,
                        "args": {
                            "x_TD": "bf16[8, 1024] stride (1024, 1)",
                            "weight_D": "bf16[1024] stride (1,)",
                            "eps": "1e-06",
                        },
                    },
                    {
                        "kind": "native",
                        "calls": 1,
                        "first_step": 2,
                        "args": {
                            "x_TD": "bf16[8, 512] stride (1024, 1)",
                            "weight_D": "bf16[512] stride (1,)",
                            "eps": "1e-06",
                        },
                    },
                ]
            },
        )

    def test_other_calls_of_native_are_not_fallbacks(self):
        fallbacks = self._install()
        with FakeTensorMode():
            x, w = _norm_inputs(8)
            # The kernel takes 32 rows (its fake implementation runs here).
            norm.offset_rmsnorm(*_norm_inputs(32), eps=1e-6, backend="triton")
            # Native asked for, directly or by backend; another module's
            # native that calls offset_rmsnorm's under its own name.
            norm.native_offset_rmsnorm(x, w, eps=1e-6)
            norm.offset_rmsnorm(x, w, eps=1e-6, backend="native")
            residual_norm.residual_sum_and_offset_rmsnorm(
                x, x, w, eps=1e-6, backend="native"
            )
        self.assertEqual(fallbacks.native, {})
        self.assertEqual(fallbacks.signatures(), {})

    def test_strict_raises_before_native_runs(self):
        # The hook wraps the native it finds: a mock with native's signature.
        with mock.patch.object(norm, "native_offset_rmsnorm", autospec=True) as native:
            fallbacks = e2e_fallbacks.install(_BOUND, strict=True)
            try:
                with (
                    FakeTensorMode(),
                    self.assertRaisesRegex(
                        e2e_fallbacks.KernelFallbackError,
                        r"offset_rmsnorm: the triton backend of offset_rmsnorm ran "
                        r"native_offset_rmsnorm for x_TD=bf16\[8, 1024\] stride "
                        r"\(1024, 1\), weight_D=bf16\[1024\] stride \(1,\), eps=1e-06",
                    ),
                ):
                    norm.offset_rmsnorm(*_norm_inputs(8), eps=1e-6, backend="triton")
            finally:
                fallbacks.uninstall()
        native.assert_not_called()
        self.assertEqual(fallbacks.native, {"offset_rmsnorm": 1})

    def test_uninstall_restores_native(self):
        native = norm.native_offset_rmsnorm
        fallbacks = e2e_fallbacks.install(_BOUND)
        self.assertIsNot(norm.native_offset_rmsnorm, native)
        fallbacks.uninstall()
        self.assertIs(norm.native_offset_rmsnorm, native)

    def test_an_op_it_cant_hook_is_listed(self):
        fallbacks = self._install({"some_point": "e2e_bound.no_such_op__triton"})
        self.assertEqual(fallbacks.hooked, {})
        self.assertIn("some_point", fallbacks.unhooked)

    def test_backward_that_runs_natives_ops(self):
        # shared_expert_gate's triton backward runs native's ops for a
        # non-contiguous tangent; on CPU tensors, with its kernel stubbed.
        g, out = torch.randn(4, 1), torch.randn(4, 128)
        grads = [torch.zeros(4, 1), torch.zeros(4, 128)]
        impl = gate._OP._backward_impl
        with mock.patch.object(gate.kernels, "backward", return_value=grads) as kernel:
            fallbacks = e2e_fallbacks.install(
                {"shared_expert_gate": "e2e_bound.shared_expert_gate__triton"}
            )
            try:
                self.assertEqual(fallbacks.backward_hooked, ["shared_expert_gate"])
                backward = gate._OP._backward_impl
                backward([g, out], [], [torch.randn(4, 128)])
                self.assertEqual(fallbacks.backward, {})
                backward([g, out], [], [torch.randn(128, 4).t()])
            finally:
                fallbacks.uninstall()
            self.assertIs(gate.kernels.backward, kernel)
        self.assertIs(gate._OP._backward_impl, impl)
        self.assertEqual(kernel.call_count, 1)
        self.assertEqual(fallbacks.backward, {"shared_expert_gate": 1})
        (entry,) = fallbacks.signatures()["shared_expert_gate"]
        self.assertEqual(
            (entry["kind"], entry["args"]),
            ("backward", {"tangent_0": "fp32[4, 128] stride (1, 4) on cpu"}),
        )

    def test_every_bound_op_can_be_hooked(self):
        # The e2e runs hook every override they bind; and every op listed
        # with an eager backward binds triton.
        bound = e2e_kernels.KERNELS
        fallbacks = self._install(bound)
        self.assertEqual(fallbacks.unhooked, {})
        self.assertEqual(sorted(fallbacks.hooked), sorted(bound))
        for op in e2e_fallbacks.EAGER_BACKWARD_OPS:
            self.assertEqual(e2e_kernels.bound_backend(op), "triton", op)
        self.assertEqual(
            sorted(fallbacks.backward_hooked),
            sorted(e2e_fallbacks.EAGER_BACKWARD_OPS),
        )


class TestCollect(unittest.TestCase):
    _SIG = {"kind": "native", "calls": 3, "first_step": 1, "args": {"x": "..."}}

    def test_counts_over_steps(self):
        steps = [
            {
                "calls": {"a": 4, "b": 2},
                "fallbacks": {"a": 1},
                "backward_fallbacks": {},
            },
            {
                "calls": {"a": 4, "b": 2},
                "fallbacks": {"a": 2},
                "backward_fallbacks": {"b": 1},
            },
            {"calls": {}, "fallbacks": {}, "backward_fallbacks": {}},  # graph replay
        ]
        backward_sig = dict(self._SIG, kind="backward", calls=1)
        res = {
            "steps": steps,
            "fallback_signatures": {"a": [self._SIG], "b": [backward_sig]},
        }
        self.assertEqual(
            collect._fallbacks(res),
            {
                "a": {
                    "calls": 8,
                    "native": 3,
                    "backward": 0,
                    "signatures": [self._SIG],
                },
                "b": {
                    "calls": 4,
                    "native": 0,
                    "backward": 1,
                    "signatures": [backward_sig],
                },
            },
        )

    def test_strict_run_stopped_in_its_first_step(self):
        res = {
            "steps": [],
            "error": "KernelFallbackError: ...",
            "fallback_signatures": {"a": [dict(self._SIG, calls=1)]},
        }
        self.assertEqual(
            collect._fallbacks(res),
            {
                "a": {
                    "calls": None,
                    "native": 1,
                    "backward": 0,
                    "signatures": [dict(self._SIG, calls=1)],
                }
            },
        )

    def test_none_fell_back(self):
        res = {
            "steps": [{"calls": {"a": 4}, "fallbacks": {}, "backward_fallbacks": {}}],
            "fallback_signatures": {},
        }
        self.assertEqual(collect._fallbacks(res), {})

    def test_unknown(self):
        self.assertIsNone(collect._fallbacks(None))
        # A run from before the count.
        self.assertIsNone(collect._fallbacks({"steps": [{"calls": {"a": 4}}]}))


if __name__ == "__main__":
    unittest.main()
