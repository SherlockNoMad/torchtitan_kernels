# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.scatter_vision_embeds``."""

import inspect
import random
import unittest
from unittest import mock

import torch

from contract import forward_backward, OpContract
from torchtitan_kernels.interfaces import scatter_vision_embeds as op

KERNEL = "torchtitan_kernels.interfaces.scatter_vision_embeds.scatter_vision_embeds"

# (num_tokens, dims, vision_embeds dtype): every model's dims at a few token
# counts, packed as packed_runs lays them out (16384 tokens hold 36
# images, 96 one), and one case whose vision rows are fp32.
CASES = [
    (t, dims, torch.bfloat16)
    for dims in op.MODEL_DIMS.values()
    for t in (16384, 4096, 96)
] + [(4096, op.MODEL_DIMS["Qwen3.6 27B"], torch.float32)]


def packed_runs(num_tokens):
    """``vision_positions`` for ``num_tokens`` packed image-caption samples:
    each sample is a short text span (chat template and caption, 8 to 64
    tokens), then one image of h x w merged patches (8 to 32 each: 256 to
    1024 pixels a side at Qwen3.5's 32-pixel merged patch), until the next
    sample doesn't fit. A batch too short for a whole sample holds one image
    of half its tokens. The same ``num_tokens`` always gives the same runs."""
    rng = random.Random(num_tokens)
    runs, position = [], 0
    while True:
        start = position + rng.randint(8, 64)
        num_rows = rng.randint(8, 32) * rng.randint(8, 32)
        if start + num_rows > num_tokens:
            break
        runs.append((len(runs), start, num_rows))
        position = start + num_rows
    return runs or [(0, num_tokens // 4, max(1, num_tokens // 2))]


class TestScatterVisionEmbeds(OpContract, unittest.TestCase):
    OP = staticmethod(op.scatter_vision_embeds)
    NATIVE = staticmethod(op.native_scatter_vision_embeds)
    BACKEND = op.Backend
    get_numerics = staticmethod(op.get_numerics)
    CASES = CASES
    NON_TOKEN_PRIMALS = (1,)  # vision_embeds: indexed by vision row

    def model_case(self, model, dims, num_tokens):
        return (num_tokens, dims, torch.bfloat16)

    def make_inputs(self, case, seed=0):
        num_tokens, dims, vision_dtype = case
        num_vision_rows = sum(n for _, _, n in packed_runs(num_tokens))
        torch.manual_seed(seed)
        cuda = {"device": "cuda"}
        inputs_embeds_TD = torch.randn(
            num_tokens, dims["D"], dtype=torch.bfloat16, **cuda
        ).requires_grad_(True)
        vision_embeds_VD = torch.randn(
            num_vision_rows, dims["D"], dtype=vision_dtype, **cuda
        ).requires_grad_(True)
        # Some -0.0 in the tangent: the vision gradient keeps them with one
        # run and turns them to +0.0 with two or more.
        tangent_TD = torch.randn_like(inputs_embeds_TD)
        tangent_TD[torch.rand_like(tangent_TD, dtype=torch.float32) < 0.01] = -0.0
        return [inputs_embeds_TD, vision_embeds_VD], [tangent_TD]

    def scalars(self, case):
        return {"vision_positions": packed_runs(case[0])}

    def torchtitan_reference(self):
        from torchtitan.models.common import multimodal

        reference = inspect.unwrap(multimodal.scatter_vision_embeds)

        # torchtitan takes vision_embeds by keyword only.
        def call(inputs_embeds, vision_embeds, *, vision_positions):
            return reference(
                inputs_embeds,
                vision_embeds=vision_embeds,
                vision_positions=vision_positions,
            )

        return call

    def unsupported_inputs(self, backend):
        num_tokens, dims, _ = CASES[0]
        d = dims["D"]
        num_vision_rows = sum(n for _, _, n in packed_runs(num_tokens))
        cuda = {"device": "cuda", "dtype": torch.bfloat16}
        inputs_TD = torch.randn(num_tokens, d, **cuda)
        vision_VD = torch.randn(num_vision_rows, d, **cuda)
        return [
            [inputs_TD.double(), vision_VD],  # fp64
            [inputs_TD, vision_VD.double()],
            [torch.randn(d, num_tokens, **cuda).t(), vision_VD],  # non-contiguous
            [inputs_TD, torch.randn(d, num_vision_rows, **cuda).t()],
            [inputs_TD, torch.randn(num_vision_rows, d // 2, **cuda)],  # another D
            [inputs_TD.unsqueeze(0), vision_VD],  # [B, T, D]
        ]

    def _bitwise(self, inputs_TD, vision_VD, runs):
        tangent_TD = torch.randn_like(inputs_TD)
        tangent_TD[torch.rand_like(tangent_TD, dtype=torch.float32) < 0.01] = -0.0
        primals = [inputs_TD.requires_grad_(True), vision_VD.requires_grad_(True)]
        kw = {"vision_positions": runs}
        self.assert_bitwise(
            forward_backward(self._op, primals, [tangent_TD], backend="triton", **kw),
            forward_backward(type(self).NATIVE, primals, [tangent_TD], **kw),
        )

    def test_triton_bitwise_at_edges(self):
        # Runs at the first and last tokens, an empty run, a one-row run, and
        # runs out of start order (each entry still owns the next vision rows).
        torch.manual_seed(0)
        cuda = {"device": "cuda", "dtype": torch.bfloat16}
        layouts = {
            "edges": (40, [(0, 0, 3), (1, 7, 0), (2, 12, 1), (3, 36, 4)]),
            "unsorted": (40, [(0, 20, 5), (1, 2, 6), (2, 30, 10)]),
            "one run of every token": (17, [(0, 0, 17)]),
            "empty run and one run": (17, [(0, 3, 0), (1, 4, 5)]),
            # More runs than a launch takes as arguments: the table on the
            # GPU. Adjacent runs, covering every token.
            "40 adjacent runs": (200, [(i, 5 * i, 5) for i in range(40)]),
        }
        for name, (num_tokens, runs) in layouts.items():
            num_vision_rows = sum(n for _, _, n in runs)
            for d in (5120, 2048, 72):
                with self.subTest(layout=name, D=d):
                    self._bitwise(
                        torch.randn(num_tokens, d, **cuda),
                        torch.randn(num_vision_rows, d, **cuda),
                        runs,
                    )

    def test_triton_bitwise_dtypes(self):
        # Each of bf16, fp16 and fp32 for either input: casts both ways. 36
        # runs: the table on the GPU (the model cases' 4096 tokens pass theirs
        # as arguments).
        dtypes = (torch.bfloat16, torch.float16, torch.float32)
        runs = packed_runs(16384)
        num_vision_rows = sum(n for _, _, n in runs)
        for inputs_dtype in dtypes:
            for vision_dtype in dtypes:
                with self.subTest(inputs=inputs_dtype, vision=vision_dtype):
                    torch.manual_seed(0)
                    self._bitwise(
                        torch.randn(16384, 512, device="cuda", dtype=inputs_dtype),
                        torch.randn(
                            num_vision_rows, 512, device="cuda", dtype=vision_dtype
                        ),
                        runs,
                    )

    def test_triton_non_contiguous_tangent(self):
        primals, _ = self.make_inputs(CASES[1])
        kw = self.scalars(CASES[1])
        tangent_TD = torch.randn(
            primals[0].shape[::-1], device="cuda", dtype=torch.bfloat16
        ).t()
        self.assert_bitwise(
            forward_backward(self._op, primals, [tangent_TD], backend="triton", **kw),
            forward_backward(type(self).NATIVE, primals, [tangent_TD], **kw),
        )

    def test_triton_rejects_bad_runs(self):
        cuda = {"device": "cuda", "dtype": torch.bfloat16}
        inputs_TD = torch.randn(32, 64, **cuda)
        vision_VD = torch.randn(8, 64, **cuda)
        bad = {
            "overlap": [(0, 2, 4), (1, 4, 4)],
            "past the last token": [(0, 2, 4), (1, 30, 4)],
            "negative start": [(0, -2, 4), (1, 8, 4)],
            "too few rows": [(0, 2, 4)],
        }
        for name, runs in bad.items():
            with self.subTest(runs=name), self.assertRaises(ValueError):
                self._op(inputs_TD, vision_VD, vision_positions=runs, backend="triton")

    def test_run_counts(self):
        # The cases cover one run (the vision gradient keeps -0.0) and many.
        counts = {len(packed_runs(t)) for t, _, _ in CASES}
        self.assertIn(1, counts)
        self.assertGreater(max(counts), 20)

    def test_runs_must_consume_vision_rows(self):
        primals, _ = self.make_inputs(CASES[-1])
        runs = packed_runs(CASES[-1][0])
        with self.assertRaisesRegex(ValueError, "consume"):
            self._op(*primals, vision_positions=runs[:-1])

    def test_override_kernels_routes_to_kernel(self):
        # torchtitan's scatter_vision_embeds runs the default backend (triton)
        # inside override_kernels, with the arguments it passes.
        scatter = self.torchtitan_override_point()
        if scatter is None:
            self.skipTest("no torchtitan override point")
        from torchtitan.distributed.kernel_override import override_kernels

        primals, tangents = self.make_inputs(CASES[1])
        runs = packed_runs(CASES[1][0])

        def as_torchtitan_calls(fn):
            def call(inputs_embeds, vision_embeds):
                return fn(
                    inputs_embeds, vision_embeds=vision_embeds, vision_positions=runs
                )

            return call

        triton = op._triton_scatter_vision_embeds
        with mock.patch.object(
            op, "_triton_scatter_vision_embeds", wraps=triton
        ) as spy:
            with override_kernels({"scatter_vision_embeds": KERNEL}):
                got = forward_backward(as_torchtitan_calls(scatter), primals, tangents)
        spy.assert_called_once()
        self.assert_bitwise(
            got,
            forward_backward(
                as_torchtitan_calls(inspect.unwrap(scatter)), primals, tangents
            ),
        )

    def torchtitan_override_point(self):
        # SherlockNoMad/torchtitan#32 declares torchtitan's scatter_vision_embeds
        # an override point; None for torchtitan without it.
        try:
            from torchtitan.distributed.kernel_override import resolve_kernels
            from torchtitan.models.common import multimodal
        except ImportError:
            return None
        try:
            resolve_kernels({"scatter_vision_embeds": op.scatter_vision_embeds})
        except ValueError:  # the name isn't declared
            return None
        return multimodal.scatter_vision_embeds


if __name__ == "__main__":
    unittest.main()
