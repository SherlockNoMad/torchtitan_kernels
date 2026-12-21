# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/e2e_trainer.py's helpers: the GPU state read from
nvidia-smi, the bounded wait for a free GPU, and the recipe settings turned
off for a clean step. CPU only: nvidia-smi and time are mocked."""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

try:
    import e2e_trainer
except ImportError:  # needs torchtitan with kernel_override
    e2e_trainer = None


@unittest.skipIf(e2e_trainer is None, "needs torchtitan")
class TestTrainerHelpers(unittest.TestCase):
    def test_gpu_state(self):
        self.assertEqual(
            e2e_trainer._parse_gpu_state("1965, 1180.52, 0x0000000000000004"),
            {"sm_mhz": 1965, "power_w": 1180.52, "throttle": ["sw_power_cap"]},
        )
        self.assertEqual(
            e2e_trainer._parse_gpu_state("1410, [N/A], 0x0000000000000081"),
            {
                "sm_mhz": 1410,
                "power_w": None,
                "throttle": ["gpu_idle", "hw_power_brake_slowdown"],
            },
        )
        # a bit nvml.h may add later is kept, as hex
        self.assertEqual(
            e2e_trainer._parse_gpu_state("1, 2, 0x1000")["throttle"], ["0x1000"]
        )
        self.assertIsNone(e2e_trainer._parse_gpu_state("garbage"))

    def test_gpu_state_without_nvidia_smi(self):
        with mock.patch.object(
            e2e_trainer.subprocess, "run", side_effect=FileNotFoundError
        ):
            self.assertIsNone(e2e_trainer._gpu_state("GPU-a"))
        self.assertIsNone(e2e_trainer._gpu_state(None))

    def _wait(self, seen, limit):
        clock = [0.0]
        sleep = lambda s: clock.__setitem__(0, clock[0] + s)
        with (
            mock.patch.object(e2e_trainer, "_gpu_neighbors", side_effect=seen),
            mock.patch.object(e2e_trainer.time, "sleep", side_effect=sleep),
            mock.patch.object(
                e2e_trainer.time, "monotonic", side_effect=lambda: clock[0]
            ),
        ):
            return e2e_trainer._wait_for_free_gpu("GPU-a", limit, poll_s=10)

    def test_free_gpu_no_wait(self):
        self.assertEqual(
            self._wait([(0, 0.0)], 600), {"s": 0.0, "neighbors": 0, "cleared": True}
        )

    def test_waits_until_others_leave(self):
        got = self._wait([(1, 5.0), (1, 5.0), (0, 0.0)], 600)
        self.assertEqual(got, {"s": 20.0, "neighbors": 1, "cleared": True})

    def test_the_wait_is_bounded(self):
        got = self._wait([(2, 9.0)] * 10, 25)
        self.assertEqual(got, {"s": 25.0, "neighbors": 2, "cleared": False})

    def test_unknown_neighbors_dont_wait(self):
        self.assertEqual(
            self._wait([None], 600), {"s": 0.0, "neighbors": None, "cleared": None}
        )

    def test_clean_step(self):
        cfg = types.SimpleNamespace(
            profiler=types.SimpleNamespace(
                trace=object(), memory_snapshot=None, kernel_spans=object()
            ),
            metrics=types.SimpleNamespace(log_freq=1),
        )
        meta = e2e_trainer._clean_step(cfg, 13)
        self.assertEqual(
            meta,
            {
                "profiler_off": ["trace", "kernel_spans"],
                "recipe_log_freq": 1,
                "log_freq": 14,
            },
        )
        self.assertEqual(
            (
                cfg.profiler.trace,
                cfg.profiler.memory_snapshot,
                cfg.profiler.kernel_spans,
            ),
            (None, None, None),
        )
        # torchtitan logs at step 1 or when step % log_freq == 0: only step 1
        self.assertEqual(
            [s for s in range(1, 14) if s == 1 or s % cfg.metrics.log_freq == 0], [1]
        )


if __name__ == "__main__":
    unittest.main()
