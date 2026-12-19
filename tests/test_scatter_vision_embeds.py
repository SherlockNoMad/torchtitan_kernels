# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``torchtitan_kernels.interfaces.scatter_vision_embeds``."""

import inspect
import random
import unittest

import torch

from contract import OpContract
from torchtitan_kernels.interfaces import scatter_vision_embeds as op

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


if __name__ == "__main__":
    unittest.main()
