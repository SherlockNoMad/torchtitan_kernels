# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/collect.py's timing: native and all compared on one GPU (the
mean of each A/B/A pair), the case's noise floor and drift flag, attribution
within noise, and older results without a GPU, unpaired. CPU only: run
results written as JSON."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

import collect  # noqa: E402
import e2e_kernels  # noqa: E402

CASE = "llama3_8b"
K1, K2 = sorted(e2e_kernels.BACKENDS)[:2]


def _result(ms, gpu=None, index=None, calls=None, error=None, wall_s=None, **step):
    """One run's e2e.json: 3 warm-up steps, then every timed step at ``ms``
    (a list: one per step)."""
    ms = [ms] * 4 if isinstance(ms, (int, float)) else ms
    steps = [
        dict(
            {
                "step": i + 1,
                "ms": v,
                "tokens": 8192,
                "loss": 1.0,
                "loss_hex": (1.0).hex(),
                "grad_norm": 2.0,
                "grad_norm_hex": (2.0).hex(),
                "max_allocated_gib": 10.0,
                "max_reserved_gib": 12.0,
                "calls": calls or {},
                "gpu_neighbors": 0,
            },
            **step,
        )
        for i, v in enumerate([5000.0, 900.0, 800.0] + ms)
    ]
    out = {
        "error": error,
        "steps": steps,
        "graphs": True,
        "steps_requested": len(steps),
    }
    out["kernels"] = {K1: "x", K2: "y"} if calls else {}
    if gpu is not None:
        out["gpu_uuid"], out["gpu_index"] = gpu, index
    if wall_s is not None:
        out["wall_s"] = wall_s
    return out


class TestCollectTiming(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _write(self, root: str, runs: dict) -> Path:
        d = self.tmp / root / CASE
        for name, res in runs.items():
            (d / name).mkdir(parents=True, exist_ok=True)
            (d / name / "e2e.json").write_text(json.dumps(res))
        return d

    def _aba(self, gpu, index, native, kern, calls=None, **extra):
        """A case's A/B/A runs on one GPU: (native, native.rep2), (all, all.rep2)."""
        calls = calls or {K1: 2, K2: 1}
        return dict(
            {
                "native": _result(native[0], gpu, index),
                "all": _result(kern[0], gpu, index, calls=calls),
                "all.rep2": _result(kern[1], gpu, index, calls=calls),
                "native.rep2": _result(native[1], gpu, index),
            },
            **extra,
        )

    def test_same_gpu_means_and_noise_floor(self):
        d = self._write("out", self._aba("GPU-a", "2", (100.0, 101.0), (90.0, 90.9)))
        c = collect.summarize([d])
        self.assertEqual(c["pairing"], "same_gpu")
        self.assertEqual(c["gpu_index"], "2")
        self.assertEqual(c["gpu_uuid"], "GPU-a")
        self.assertAlmostEqual(c["native"]["step_ms"], 100.5)
        self.assertEqual(
            c["native"]["step_ms_runs"], [100.0, 101.0]
        )  # A, then the repeat
        self.assertAlmostEqual(c["kernels"]["step_ms"], 90.45)
        self.assertAlmostEqual(c["speedup"], 100.5 / 90.45)
        self.assertAlmostEqual(c["native_spread_pct"], 100 / 100.5)
        self.assertAlmostEqual(c["kernels_spread_pct"], 100 * 0.9 / 90.45)
        self.assertAlmostEqual(c["noise_floor_pct"], 100 / 100.5)  # the larger
        self.assertIs(c["drift"], False)
        self.assertIs(c["gain_within_noise"], False)  # 10% against a 1% floor

    def test_drift_above_one_percent(self):
        d = self._write("out", self._aba("GPU-a", "0", (100.0, 103.0), (90.0, 90.0)))
        c = collect.summarize([d])
        self.assertAlmostEqual(c["noise_floor_pct"], 300 / 101.5)
        self.assertIs(c["drift"], True)

    def test_attribution_within_noise(self):
        runs = self._aba("GPU-a", "1", (100.0, 102.0), (95.0, 95.0))  # floor ~1.98%
        runs[f"only_{K1}"] = _result(98.0, "GPU-a", "1")  # 3.0%: within 2 floors
        runs[f"only_{K2}"] = _result(94.0, "GPU-a", "1")  # 6.9%: beyond
        c = collect.summarize([self._write("out", runs)])
        rows = {r["name"]: r for r in c["attribution"]}
        self.assertAlmostEqual(rows[K1]["gain_pct"], 300 / 101)
        self.assertIs(rows[K1]["within_noise"], True)
        self.assertIs(rows[K2]["within_noise"], False)
        for r in rows.values():
            self.assertEqual(r["pairing"], "same_gpu")
            self.assertEqual(r["native_step_ms"], 101.0)

    def test_never_takes_the_fastest_run_across_gpus(self):
        # GPU b is faster at both; the fastest native (b) against the fastest
        # all (a) would mix them.
        a = self._write("a", self._aba("GPU-a", "0", (100.0, 100.2), (90.0, 90.1)))
        b = self._write("b", self._aba("GPU-b", "3", (95.0, 97.0), (85.0, 85.5)))
        c = collect.summarize([a, b])
        self.assertEqual(c["pairing"], "same_gpu")
        # Both complete: the lower noise floor (GPU a) is the baseline.
        self.assertEqual(c["gpu_index"], "0")
        self.assertEqual(c["native"]["step_ms_runs"], [100.0, 100.2])
        self.assertEqual(c["kernels"]["step_ms_runs"], [90.0, 90.1])

    def test_the_gpu_with_the_most_runs_wins(self):
        a = self._write("a", self._aba("GPU-a", "0", (100.0, 104.0), (90.0, 90.0)))
        b = self._write(
            "b",
            {
                "native": _result(95.0, "GPU-b", "3"),
                "all": _result(85.0, "GPU-b", "3", calls={K1: 1}),
            },
        )
        c = collect.summarize([b, a])
        self.assertEqual(c["gpu_index"], "0")

    def test_an_override_run_compares_with_native_on_its_gpu(self):
        a = self._write("a", self._aba("GPU-a", "0", (100.0, 100.0), (90.0, 90.0)))
        b = self._write(
            "b",
            {
                "native": _result(95.0, "GPU-b", "3"),
                f"only_{K1}": _result(94.0, "GPU-b", "3"),
            },
        )
        c = collect.summarize([a, b])
        row = next(r for r in c["attribution"] if r["name"] == K1)
        self.assertEqual(row["pairing"], "same_gpu")
        self.assertEqual(row["gpu_index"], "3")
        self.assertEqual(row["native_step_ms"], 95.0)
        self.assertAlmostEqual(row["gain_pct"], 100 / 95)

    def test_no_native_on_the_gpu_falls_back_across_gpus(self):
        runs = self._aba("GPU-a", "0", (100.0, 100.0), (90.0, 90.0))
        runs[f"only_{K1}"] = _result(99.0, "GPU-c", "2")
        c = collect.summarize([self._write("out", runs)])
        row = next(r for r in c["attribution"] if r["name"] == K1)
        self.assertEqual(row["pairing"], "cross_gpu")
        self.assertEqual(row["native_step_ms"], 100.0)
        self.assertNotIn("within_noise", row)  # a cross-GPU gain isn't noise-checked

    def test_native_and_all_on_different_gpus(self):
        d = self._write(
            "out",
            {
                "native": _result(100.0, "GPU-a", "0"),
                "all": _result(90.0, "GPU-b", "1", calls={K1: 1}),
            },
        )
        c = collect.summarize([d])
        self.assertEqual(c["pairing"], "cross_gpu")
        self.assertIsNone(c["noise_floor_pct"])
        self.assertIsNone(c["drift"])
        self.assertAlmostEqual(c["speedup"], 100 / 90)
        self.assertIsNone(c["gain_within_noise"])

    def test_one_run_each_has_no_floor(self):
        d = self._write(
            "out",
            {
                "native": _result(100.0, "GPU-a", "0"),
                "all": _result(90.0, "GPU-a", "0", calls={K1: 1}),
            },
        )
        c = collect.summarize([d])
        self.assertEqual(c["pairing"], "same_gpu")
        self.assertIsNone(c["noise_floor_pct"])
        self.assertIsNone(c["drift"])

    def test_legacy_runs_collect_unpaired(self):
        """Older results record no GPU and have no repeats: as before, the
        fastest repeat of each across roots, marked unpaired, no floor."""
        a = self._write(
            "a",
            {
                "native": _result(100.0),
                "all": _result(91.0, calls={K1: 2}),
                f"only_{K1}": _result(97.0),
            },
        )
        b = self._write(
            "b",
            {
                "native": _result(98.0),
                "all": _result(90.0, calls={K1: 2}),
                f"only_{K1}": _result(96.0),
            },
        )
        c = collect.summarize([a, b])
        self.assertEqual(c["pairing"], "unpaired")
        self.assertEqual(c["native"]["step_ms"], 98.0)
        self.assertEqual(c["native"]["repeats"], 2)
        self.assertEqual(c["kernels"]["step_ms"], 90.0)
        self.assertIsNone(c["noise_floor_pct"])
        self.assertIsNone(c["drift"])
        self.assertIsNone(c["gpu_index"])
        self.assertIsNone(c["gain_within_noise"])
        row = c["attribution"][0]
        self.assertEqual(
            (row["name"], row["step_ms"], row["pairing"]), (K1, 96.0, "unpaired")
        )
        self.assertAlmostEqual(row["gain_pct"], 200 / 98)
        self.assertNotIn("within_noise", row)
        self.assertTrue(
            c["bitwise"]["default_mode"]["checked"]
        )  # the pair from one root

    def test_failed_all_run(self):
        # all stopped in its warm-up: no step time
        failed = _result([], "GPU-a", "0", error="RuntimeError: boom")
        d = self._write("out", {"native": _result(100.0, "GPU-a", "0"), "all": failed})
        c = collect.summarize([d])
        self.assertIsNone(c["pairing"])
        self.assertEqual(c["kernels"]["error"], "RuntimeError: boom")
        self.assertEqual(c["native"]["step_ms"], 100.0)
        self.assertNotIn("speedup", c)

    def test_set_aside_and_deterministic_runs_are_not_repeats(self):
        runs = self._aba("GPU-a", "0", (100.0, 100.0), (90.0, 90.0))
        runs["native.shared1"] = _result(150.0, "GPU-a", "0")  # set aside: shared GPU
        runs["native-det"] = _result(120.0, "GPU-a", "0")
        c = collect.summarize([self._write("out", runs)])
        self.assertEqual(c["native"]["step_ms_runs"], [100.0, 100.0])

    def test_wall_time(self):
        runs = {
            "native": _result(100.0, "GPU-a", "0", wall_s=50.0),
            "all": _result(90.0, "GPU-a", "0", calls={K1: 1}, wall_s=40.5),
        }
        a = self._write("a", runs)
        b = self._write("b", {"native": _result(100.0, "GPU-a", "0", wall_s=10.0)})
        self.assertEqual(collect.summarize([b, a])["wall_s"], 90.5)

    def test_gpu_state_over_the_timed_steps(self):
        res = _result(
            100.0,
            "GPU-a",
            "0",
            sm_clock_mhz=[1900, 1800],
            power_w=[1150.0, 1190.0],
            throttle_reasons=["sw_power_cap"],
        )
        res["steps"][0]["throttle_reasons"] = [
            "hw_slowdown"
        ]  # a warm-up step: left out
        t = collect._timing(res)
        self.assertEqual(t["sm_clock_mhz"], 1850.0)
        self.assertEqual(t["power_w"], 1170.0)
        self.assertEqual(t["throttle_reasons"], ["sw_power_cap"])
        self.assertEqual((t["gpu_uuid"], t["gpu_index"]), ("GPU-a", "0"))
        legacy = collect._timing(_result(100.0))
        self.assertIsNone(legacy["sm_clock_mhz"])
        self.assertIsNone(legacy["gpu_uuid"])


if __name__ == "__main__":
    unittest.main()
