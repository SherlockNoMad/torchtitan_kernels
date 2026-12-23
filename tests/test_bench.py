# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/bench.py: how ``--gpus`` splits a run into jobs and finds the
GPUs. CPU only; nothing is benchmarked."""

import itertools
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench  # noqa: E402


class TestModelCases(unittest.TestCase):
    def test_debug_models_left_out(self):
        # Debug models aren't perf targets: no case of theirs is measured.
        import importlib

        for op_name in ("cos_sin_vision_rope", "layer_norm", "flux_apply_rope"):
            op_module = importlib.import_module(
                f"torchtitan_kernels.interfaces.{op_name}"
            )
            self.assertTrue(any("debug" in m.lower() for m in op_module.MODEL_DIMS))
            cases = bench._model_cases(bench._test_case(op_name), op_module, 4096)
            models = [m for _, ms in cases for m in ms]
            self.assertTrue(models, op_name)
            self.assertFalse([m for m in models if "debug" in m.lower()], op_name)


class TestJobs(unittest.TestCase):
    def test_every_op_and_token_count_once_longest_first(self):
        ops, tokens = ["clamped_swiglu", "swiglu"], [4096, 262144]
        jobs = bench._jobs(ops, tokens)
        self.assertCountEqual(jobs, itertools.product(ops, tokens, [False]))
        # swiglu runs many more cases than clamped_swiglu, and 256k tokens
        # take longer than 4k.
        self.assertEqual(jobs[0], ("swiglu", 262144, False))
        self.assertEqual(jobs[-1], ("clamped_swiglu", 4096, False))

    def test_rl_token_counts_forward_only_and_once(self):
        # A count in both lists runs once, with its backward.
        self.assertEqual(bench._runs([4096], [16, 4096]), [(4096, False), (16, True)])
        jobs = bench._jobs(["swiglu"], [4096], [16, 4096, 8192])
        self.assertCountEqual(
            jobs,
            [("swiglu", 4096, False), ("swiglu", 16, True), ("swiglu", 8192, True)],
        )
        # Without the backward, 8k costs less than 4k with it.
        self.assertEqual(jobs[0], ("swiglu", 4096, False))

    def test_default_rl_token_counts(self):
        # Decode (sequences per generator DP rank) and the prefill chunk caps.
        self.assertEqual(bench._RL_TOKENS, [16, 64, 256, 1024, 2048, 8192])
        self.assertFalse(set(bench._RL_TOKENS) & set(bench._TOKENS))


class TestVisibleGpus(unittest.TestCase):
    def _visible(self, count, env):
        environ = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        if env is not None:
            environ["CUDA_VISIBLE_DEVICES"] = env
        with (
            mock.patch.dict(os.environ, environ, clear=True),
            mock.patch.object(bench.torch.cuda, "device_count", return_value=count),
        ):
            return bench._visible_gpus()

    def test_every_device_without_the_variable(self):
        self.assertEqual(self._visible(4, None), ["0", "1", "2", "3"])

    def test_the_variable_names_the_devices(self):
        self.assertEqual(self._visible(2, "5, 7"), ["5", "7"])

    def test_only_the_devices_cuda_found(self):
        # CUDA stops at the first entry that names no device.
        self.assertEqual(self._visible(1, "3,9"), ["3"])
        self.assertEqual(self._visible(0, ""), [])


if __name__ == "__main__":
    unittest.main()
