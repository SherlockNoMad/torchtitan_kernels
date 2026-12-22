# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/e2e_shadow.py: each call of a bound kernel compared bit for
bit with its op's native backend, forward and backward, under activation
checkpointing and in CUDA graph replays. Needs a GPU."""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

import e2e_bound  # noqa: E402
import e2e_shadow  # noqa: E402

_SWIGLU = {"swiglu": "e2e_bound.swiglu__triton"}


def _gate_up(num_rows=256, dim=512):
    return torch.randn(
        num_rows, 2, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )


class _NextUlp(torch.autograd.Function):
    """Identity forward; backward moves each gradient one ulp up."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return torch.nextafter(g, torch.full_like(g, torch.inf))


class TestShadow(unittest.TestCase):
    def _install(self, kernels):
        shadow = e2e_shadow.install(kernels)
        self.addCleanup(shadow.uninstall)
        return shadow

    def _patch_bound(self, attr, fn):
        """Make ``e2e_bound.<attr>`` ``fn`` before install wraps it."""
        original = getattr(e2e_bound, attr)
        fn.__name__ = attr
        setattr(e2e_bound, attr, fn)
        self.addCleanup(setattr, e2e_bound, attr, original)
        return original

    def _swiglu_step(self, kernel):
        x = _gate_up()
        y = kernel(x)
        y.backward(torch.randn_like(y))
        torch.cuda.synchronize()
        return x, y

    def test_bitwise_kernels_report_no_mismatch(self):
        kernels = {
            "swiglu": "e2e_bound.swiglu__triton",
            "layer_norm": "e2e_bound.layer_norm__triton",
            "mask_padded_routes": "e2e_bound.mask_padded_routes__triton",
            "cross_entropy_loss": "e2e_bound.cross_entropy_loss__triton",
            "moe_router_topk": "e2e_bound.moe_router_topk__triton",
        }
        plain = {
            n: getattr(e2e_bound, p.rpartition(".")[2]) for n, p in kernels.items()
        }
        shadow = self._install(kernels)
        self.assertEqual(sorted(shadow.compared), sorted(kernels))
        torch.manual_seed(0)
        # swiglu: the gradient it passes on is the bound kernel's
        x = _gate_up()
        g = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
        e2e_bound.swiglu__triton(x).backward(g)
        ref = x.detach().clone().requires_grad_()
        plain["swiglu"](ref).backward(g)
        self.assertTrue(
            torch.equal(x.grad.view(torch.int16), ref.grad.view(torch.int16))
        )
        # layer_norm: tuple and float arguments
        x = torch.randn(
            64, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        w, b = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16).unbind()
        w.requires_grad_(), b.requires_grad_()
        y = e2e_bound.layer_norm__triton(x, w, b, normalized_shape=(1024,), eps=1e-5)
        y.sum().backward()
        # mask_padded_routes: a tuple of an int output (no gradient) and a float one
        ids = torch.randint(0, 64, (128, 8), device="cuda")
        scores = torch.rand(128, 8, device="cuda", requires_grad=True)
        pad = torch.rand(128, device="cuda") < 0.25
        ids_m, scores_m = e2e_bound.mask_padded_routes__triton(ids, scores, pad)
        self.assertFalse(ids_m.requires_grad)
        scores_m.sum().backward()
        # cross_entropy_loss: a scalar from int labels
        logits = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
        logits.requires_grad_()
        labels = torch.randint(0, 4096, (64,), device="cuda")
        e2e_bound.cross_entropy_loss__triton(logits, labels).backward()
        # moe_router_topk: a None argument; no input requires grad, forward only
        e2e_bound.moe_router_topk__triton(
            torch.rand(128, 64, device="cuda"), None, top_k=8
        )
        torch.cuda.synchronize()
        shadow.read_step()
        summary = shadow.summary()
        for name in kernels:
            s = summary[name]
            self.assertEqual(s["verdict"], "bitwise", (name, s))
            self.assertEqual(s["calls"], 1, name)
            self.assertEqual(
                s["bwd_calls"], 0 if name == "moe_router_topk" else 1, name
            )
            self.assertIsNone(s["first_mismatch"], name)
        self.assertEqual(
            summary["layer_norm"]["signatures"][0]["args"],
            {
                "x": "bf16[64, 1024] stride (1024, 1)",
                "weight": "bf16[1024] stride (1,)",
                "bias": "bf16[1024] stride (1,) offset 1024",
                "normalized_shape[0]": "1024",
                "eps": "1e-05",
            },
        )

    def test_a_one_ulp_forward_difference_is_caught(self):
        bound = e2e_bound.swiglu__triton

        def one_ulp_up(x):  # backward: the kernel's
            y = bound(x)
            return y + (torch.nextafter(y, torch.full_like(y, torch.inf)) - y).detach()

        self._patch_bound("swiglu__triton", one_ulp_up)
        shadow = self._install(_SWIGLU)
        shadow.step = 1
        self._swiglu_step(e2e_bound.swiglu__triton)
        self.assertEqual(
            shadow.read_step(),
            {
                "swiglu": {
                    "calls": 1,
                    "fwd_mismatches": 1,
                    "bwd_calls": 1,
                    "bwd_mismatches": 0,
                }
            },
        )
        s = shadow.summary()["swiglu"]
        self.assertEqual(s["verdict"], "differs")
        self.assertEqual(s["first_mismatch"]["fwd_mismatched_outputs"], [0])
        self.assertEqual(s["first_mismatch"]["first_mismatch_step"], 1)
        self.assertEqual(
            s["first_mismatch"]["args"],
            {"gate_up_T2F": "bf16[256, 2, 512] stride (1024, 512, 1)"},
        )
        self.assertGreater(s["fwd_max_abs_diff"], 0)
        self.assertLess(s["fwd_max_abs_diff"], 0.1)  # one bf16 ulp of |y| < 16

    def test_a_one_ulp_backward_difference_is_caught(self):
        bound = e2e_bound.swiglu__triton
        self._patch_bound("swiglu__triton", lambda x: bound(_NextUlp.apply(x)))
        shadow = self._install(_SWIGLU)
        self._swiglu_step(e2e_bound.swiglu__triton)
        s = shadow.summary()["swiglu"]
        self.assertEqual((s["fwd_mismatches"], s["bwd_mismatches"]), (0, 1))
        self.assertEqual(s["first_mismatch"]["bwd_mismatched_inputs"], ["gate_up_T2F"])

    def test_same_bits_in_another_layout_are_noted(self):
        bound = e2e_bound.swiglu__triton
        self._patch_bound("swiglu__triton", lambda x: bound(x).t().contiguous().t())
        shadow = self._install(_SWIGLU)
        self._swiglu_step(e2e_bound.swiglu__triton)
        s = shadow.summary()["swiglu"]
        self.assertEqual((s["verdict"], s["layout_differs"]), ("bitwise", True))
        self.assertEqual(s["signatures"][0]["fwd_layout_differs"], [0])

    def test_activation_checkpointing_compares_the_recompute_too(self):
        shadow = self._install(_SWIGLU)
        x = _gate_up()
        g = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
        y = torch.utils.checkpoint.checkpoint(
            e2e_bound.swiglu__triton, x * 1, use_reentrant=False
        )
        y.backward(g)
        ref = x.detach().clone().requires_grad_()
        shadow.uninstall()
        e2e_bound.swiglu__triton(ref * 1).backward(g)
        self.assertTrue(
            torch.equal(x.grad.view(torch.int16), ref.grad.view(torch.int16))
        )
        s = shadow.summary()["swiglu"]
        self.assertEqual((s["calls"], s["bwd_calls"], s["verdict"]), (2, 1, "bitwise"))

    def test_graph_replays_count(self):
        shadow = self._install(_SWIGLU)
        x = _gate_up()
        g = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):  # warm-up, eager
            e2e_bound.swiglu__triton(x).backward(g)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        x.grad = None
        with torch.cuda.graph(graph):
            e2e_bound.swiglu__triton(x).backward(g)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(
            shadow.read_step()["swiglu"],
            {"calls": 4, "fwd_mismatches": 0, "bwd_calls": 4, "bwd_mismatches": 0},
        )


if __name__ == "__main__":
    unittest.main()
