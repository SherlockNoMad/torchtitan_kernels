# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/collect.py's timing: native and all compared on one GPU (the
mean of each A/B/A pair), the case's noise floor and drift flag, attribution
within noise, and older results without a GPU, unpaired; attribute.py's
attribution from a synthetic profiler trace, and collect.py's rows from it.
CPU only: run results and traces written as JSON."""

import gzip
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

import attribute  # noqa: E402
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

    def test_cudnn_version(self):
        # The case carries the cuDNN torch loaded (None for older runs).
        runs = {
            "native": _result(1000.0, calls={K1: 1}),
            "all": _result(800.0, calls={K1: 1}),
        }
        for res in runs.values():
            res["cudnn"] = 92900
        self.assertEqual(collect.summarize([self._write("out", runs)])["cudnn"], 92900)
        for res in runs.values():
            del res["cudnn"]
        self.assertIsNone(collect.summarize([self._write("old", runs)])["cudnn"])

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

    def test_attribution_from_the_profiles(self):
        runs = self._aba("GPU-a", "0", (100.0, 100.0), (90.0, 90.0))
        for name in ("native", "native.rep2"):  # a slow profiled step each
            runs[name]["profiled_steps"] = [dict(runs[name]["steps"][-1], ms=400.0)]
        runs[f"only_{K2}"] = _result(97.0, "GPU-a", "0")  # the untrusted one
        d = self._write("out", runs)
        runs_read = {"native": ["native", "native.rep2"], "all": ["all", "all.rep2"]}
        prof = {
            "steps": 1,
            "runs": runs_read,
            "pairing": "same_gpu",
            "graphs": True,
            # untagged: 90 - 10 native, 86 - 4.25 all (the others slowed)
            "native": {
                "device_busy_ms": 95.0,
                "device_ms": 90.0,
                "attributed_ms": 10.0,
            },
            "all": {"device_busy_ms": 90.0, "device_ms": 86.0, "attributed_ms": 4.25},
            "host_sync_pct": 0.0,
            "unattributed_delta_ms": {f"gemm{i}": 2.0 - i for i in range(10)},
            "overrides": {
                n: {
                    "saved_ms": ms,
                    "noise_ms": e,
                    "queued_pct": q,
                    "native_fwd_ms": 2.0,
                    "native_bwd_ms": 3.0,
                    "native_rc_ms": ms,
                    "kernel_fwd_ms": 0.5,
                    "kernel_bwd_ms": 0.5,
                    "kernel_rc_ms": 1.0,
                    "kernel_ms": 2.0,
                }
                for n, ms, e, q in ((K1, 4.75, 0.25, 99.0), (K2, 1.0, 0.5, 20.0))
            },
            "only_runs": {K2: "host-bound: 20% of its native device time queued"},
        }
        kernels = [
            dict(
                side="native", phase="fwd", name="void mul<4>(int)", ms=2.0, calls=8.0
            ),
            dict(side="kernel", phase="fwd", name="_fwd", ms=0.5, calls=4.0),
            dict(side="kernel", phase="bwd", name="_bwd", ms=0.5, calls=4.0),
        ]
        prof["overrides"][K1]["kernels"] = kernels
        (d / "attribution.json").write_text(json.dumps(prof))
        c = collect.summarize([d])
        self.assertEqual(
            c["profile"],
            {
                "steps": 1,
                "runs": runs_read,
                "pairing": "same_gpu",
                "graphs": True,
                "native_device_busy_ms": 95.0,
                "host_sync_pct": 0.0,
                "unattributed_change_ms": 1.75,
                "unattributed_delta_ms": {f"gemm{i}": 2.0 - i for i in range(8)},
            },
        )
        rows = {r["name"]: r for r in c["attribution"]}
        # each side's device time by phase, from the profile
        self.assertEqual(
            [rows[K1][f"kernel_{p}_ms"] for p in ("fwd", "bwd", "rc")],
            [0.5, 0.5, 1.0],
        )
        self.assertEqual((rows[K1]["native_rc_ms"], rows[K1]["kernel_ms"]), (4.75, 2.0))
        # and the kernels behind them, as attribute.py lists them
        self.assertEqual(rows[K1]["kernels"], kernels)
        # K1: the profile's gain and noise, of the timed native step (100
        # ms; the profile's own share is of its device-busy step), not within
        # its noise (4.75 > 2 x 0.25); no step of its own.
        self.assertEqual(rows[K1]["source"], "profile")
        self.assertEqual((rows[K1]["gain_ms"], rows[K1]["gain_pct"]), (4.75, 4.75))
        self.assertEqual(rows[K1]["attribution_noise_pct"], 0.25)
        self.assertIs(rows[K1]["within_noise"], False)
        self.assertEqual(rows[K1]["queued_pct"], 99.0)
        self.assertNotIn("step_ms", rows[K1])
        # The timing runs' profiled steps stay out of their step times.
        self.assertEqual(c["native"]["step_ms"], 100.0)
        self.assertEqual(c["noise_floor_pct"], 0.0)
        self.assertEqual(c["native"]["profiled_step_ms"], [400.0])
        # K2: its one-override run, with the profile's figures and why.
        self.assertEqual(rows[K2]["source"], "only-run")
        self.assertAlmostEqual(rows[K2]["gain_pct"], 3.0)
        self.assertEqual(
            (rows[K2]["attributed_ms"], rows[K2]["queued_pct"]), (1.0, 20.0)
        )
        self.assertTrue(rows[K2]["untrusted"].startswith("host-bound"))
        # The untrusted override's run missing: not run, not the profile's
        # gain, though its figures stay.
        (d / f"only_{K2}" / "e2e.json").unlink()
        (d / f"only_{K2}").rmdir()
        rows = {r["name"]: r for r in collect.summarize([d])["attribution"]}
        self.assertEqual(
            (rows[K2]["source"], rows[K2]["error"]), ("only-run", "not run")
        )
        self.assertNotIn("gain_ms", rows[K2])
        self.assertEqual(
            (rows[K2]["attributed_ms"], rows[K2]["native_bwd_ms"]), (1.0, 3.0)
        )
        self.assertTrue(rows[K2]["untrusted"].startswith("host-bound"))
        # Older attribution.json: no kernels, the kernel's total alone.
        for o in prof["overrides"].values():
            o.pop("kernels", None)
            for p in ("fwd", "bwd", "rc"):
                del o[f"kernel_{p}_ms"]
        (d / "attribution.json").write_text(json.dumps(prof))
        rows = {r["name"]: r for r in collect.summarize([d])["attribution"]}
        self.assertEqual(
            (rows[K1]["kernel_fwd_ms"], rows[K1]["kernel_ms"]), (None, 2.0)
        )
        self.assertEqual((rows[K1]["kernels"], rows[K2]["kernels"]), (None, None))
        # Older data, no profile: every row a one-override run.
        (d / "attribution.json").unlink()
        c = collect.summarize([d])
        self.assertIsNone(c["profile"])
        self.assertEqual({r["source"] for r in c["attribution"]}, {"only-run"})


def _trace(
    path: Path, steps: list[dict], graph: bool = False, names: dict | None = None
) -> Path:
    """A profiler trace (chrome JSON, gzipped) with one profiled step per
    entry of ``steps`` (each override phase's kernel time, us).

    Eager, per step: on the main thread a ``ko::swiglu`` range launching a
    kernel (``fwd``), an op outside any range, a host sync and a pageable
    copy (syncs) and a device copy (none); on the autograd thread a
    ``ko::swiglu:bwd`` range (the backward hooks of a node the call created)
    launching a kernel (``bwd``), then the engine's gradient accumulation
    outside it (``acc``), and inside a checkpoint node a ``ko::swiglu:rc``
    range (``rc``) and an op outside it. ``graph``: one graph launch replays
    the kernels instead, each with its node's annotation. ``names``: a phase's
    kernel name (``fwd``, ``bwd``, ``rc``; default ``k``)."""
    names = names or {}
    ev = []
    for k, t in enumerate(steps):
        t0, c = 10000.0 * k, 100 * k  # this step's time and correlation ids

        def x(cat, name, ts, dur, tid=1, **args):
            ev.append(
                dict(
                    ph="X", cat=cat, name=name, ts=t0 + ts, dur=dur, tid=tid, args=args
                )
            )

        def kernel(corr, ts, dur, cat="kernel", node=None, kname="k", **annotation):
            """A kernel (or copy) of launch ``corr``; ``node``: replayed as that
            graph node, with its annotation."""
            # the profiler gives an eager kernel graph node id 0
            x(cat, kname, ts, dur, tid=7, correlation=c + corr, **{"graph node id": 0})
            if node is not None:
                ev[-1]["args"].update({"graph node id": (2 << 32) | node}, **annotation)

        x("user_annotation", f"e2e_step#{4 + k}", 0, 5000)
        if graph:
            x("cuda_runtime", "cudaGraphLaunch", 10, 5, correlation=c + 1)
            kernel(
                1, 20, t["fwd"], node=0, kname=names.get("fwd", "k"), name="ko::swiglu"
            )
            kernel(1, 1200, 300, node=1)  # no annotation
            bwd = dict(name="ko::swiglu", autograd_phase="backward")
            kernel(1, 1700, t["bwd"], node=2, kname=names.get("bwd", "k"), **bwd)
            kernel(1, 1800, t["acc"], node=3)
            rc = dict(name="ko::swiglu", phase="rc")
            kernel(1, 1900, t["rc"], node=4, kname=names.get("rc", "k"), **rc)
            continue
        x("user_annotation", "ko::swiglu", 10, 50)
        x("cpu_op", "aten::mul", 12, 20)
        x("cuda_runtime", "cudaLaunchKernel", 14, 5, correlation=c + 1)
        # starts 6 us after its launch: not queued
        kernel(1, 20, t["fwd"], kname=names.get("fwd", "k"))
        x("cpu_op", "aten::mm", 100, 20)
        x("cuda_runtime", "cudaLaunchKernel", 105, 5, correlation=c + 2)
        kernel(2, 1200, 300)  # no override
        x("cuda_runtime", "cudaStreamSynchronize", 200, 30, correlation=c + 9)
        x("cuda_runtime", "cudaMemcpyAsync", 240, 40, correlation=c + 10)
        kernel(10, 1600, 2, "gpu_memcpy")
        ev[-1]["name"] = "Memcpy DtoH (Device -> Pageable)"
        x("cuda_runtime", "cudaMemcpyAsync", 290, 100, correlation=c + 11)
        kernel(11, 1610, 4, "gpu_memcpy")
        ev[-1]["name"] = "Memcpy DtoD (Device -> Device)"
        x("cpu_op", "autograd::engine::evaluate_function: MulBackward0", 300, 60, 2)
        x("user_annotation", "ko::swiglu:bwd", 301, 40, 2)
        x("cpu_op", "MulBackward0", 302, 38, 2)
        x("cuda_runtime", "cudaLaunchKernel", 305, 5, 2, correlation=c + 3)
        kernel(3, 1700, t["bwd"], kname=names.get("bwd", "k"))  # queued
        x("cuda_runtime", "cudaLaunchKernel", 350, 5, 2, correlation=c + 4)
        kernel(4, 1800, t["acc"])
        x("cpu_op", "CheckpointFunctionBackward", 400, 100, 2)
        x("user_annotation", "ko::swiglu:rc", 410, 30, 2)
        x("cuda_runtime", "cudaLaunchKernel", 414, 5, 2, correlation=c + 5)
        kernel(5, 1900, t["rc"], kname=names.get("rc", "k"))
        x("cuda_runtime", "cudaLaunchKernel", 452, 5, 2, correlation=c + 6)
        kernel(6, 2000, 5)  # a forward op replayed outside the range: none
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": ev}, f)
    return path


class TestAttribute(unittest.TestCase):
    """attribute.py on synthetic profiler traces: forward, backward and
    recompute assignment from the tags (eager ranges, replayed kernels'
    graph annotations), the host sync, and the saved time, a mean over the
    timing runs' profiled steps, with its noise."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_phases_of_one_override(self):
        phases = dict(fwd=100, bwd=40, acc=10, rc=20)
        for graph in (False, True):
            s = attribute.summarize(_trace(self.tmp / "n.json.gz", [phases], graph))
            o = s["overrides"]["swiglu"]
            self.assertEqual(o["device_fwd_ms"], [0.1], graph)
            # the node's own kernels: the accumulation after it is untagged
            self.assertEqual(o["device_bwd_ms"], [0.04], graph)
            self.assertEqual(o["device_rc_ms"], [0.02], graph)
            self.assertEqual(s["attributed_ms"], [0.16], graph)
        # eager
        s = attribute.summarize(_trace(self.tmp / "n.json.gz", [phases]))
        o = s["overrides"]["swiglu"]
        self.assertEqual((o["calls_fwd"], o["calls_rc"]), ([1], [1]))
        self.assertEqual(o["queued_ms"], [0.06])  # all but the forward kernel
        self.assertEqual(s["device_ms"], [0.481])
        # a stream sync and a pageable copy; the device copy is no sync
        self.assertEqual(s["host_sync_ms"], [0.07])
        # 20-120, 1200-1500, 1600-1602, 1610-1614, 1700-1740, 1800-1810, ...
        self.assertEqual(s["device_busy_ms"], [0.481])
        self.assertEqual(s["graph_kernels"], 0)
        # replayed: one graph launch; nothing queues behind it
        s = attribute.summarize(_trace(self.tmp / "g.json.gz", [phases], graph=True))
        self.assertEqual(s["graph_kernels"], 5)
        self.assertEqual(s["overrides"]["swiglu"]["eager_ms"], [0.0])

    def test_saved_time_is_the_mean_over_runs_with_their_spread(self):
        # One profiled step per run; the second native run's forward kernel
        # runs 20 us longer.
        nat = [
            dict(fwd=100, bwd=40, acc=10, rc=20),
            dict(fwd=120, bwd=40, acc=10, rc=20),
        ]
        ker = dict(fwd=30, bwd=15, acc=5, rc=10)
        for graph in (False, True):
            native = [
                attribute.summarize(_trace(self.tmp / f"n{i}.json.gz", [t], graph))
                for i, t in enumerate(nat)
            ]
            kernels = [
                attribute.summarize(_trace(self.tmp / f"k{i}.json.gz", [ker], graph))
                for i in range(2)
            ]
            cmp = attribute.compare(native, kernels, {"swiglu", "other"})
            r = cmp["overrides"]["swiglu"]
            self.assertEqual(cmp["steps"], 1)
            self.assertAlmostEqual(r["saved_ms"], 0.17 - 0.055)
            self.assertAlmostEqual(r["noise_ms"], 0.02)  # native's spread
            self.assertAlmostEqual(r["kernel_ms"], 0.055)
            self.assertAlmostEqual(r["native_fwd_ms"], 0.11)
            # the kernel's own phases: its node's backward (not the
            # accumulation after it) and its recompute under the remat node
            for p, ms in (("fwd", 0.03), ("bwd", 0.015), ("rc", 0.01)):
                self.assertAlmostEqual(r[f"kernel_{p}_ms"], ms, msg=(graph, p))
            self.assertEqual(list(cmp["overrides"]), ["swiglu"])  # "other" never ran
            # one run a side: no spread to read
            one = attribute.compare(native[:1], kernels[:1], {"swiglu"})
            self.assertIsNone(one["overrides"]["swiglu"]["noise_ms"])
            if graph:  # replayed kernels: no queued share
                self.assertIsNone(r["queued_pct"])
                continue
            busy = (0.481, 0.501)
            self.assertAlmostEqual(r["saved_pct"], 100 * 0.115 / statistics.fmean(busy))
            # queued: 60 us of 160 and of 180
            self.assertAlmostEqual(r["queued_pct"], 100 * 0.12 / 0.34)
            self.assertAlmostEqual(
                cmp["host_sync_pct"], 100 * statistics.fmean(0.07 / b for b in busy)
            )

    def test_kernels_by_side_and_phase(self):
        # native's kernels in the native runs, the kernel's in the all runs,
        # by phase: the mean over the runs of their time and launches per
        # step, adding up to the phase's figure; full names kept
        mul = "void at::native::vectorized_elementwise_kernel<4, Mul<float> >(int)"
        nat_names = dict(fwd=mul, bwd="mul_backward", rc=mul)
        ker_names = dict(
            fwd="_forward_kernel", bwd="_backward_kernel", rc="_forward_kernel"
        )
        nat = [
            dict(fwd=100, bwd=40, acc=10, rc=20),
            dict(fwd=120, bwd=40, acc=10, rc=20),
        ]
        ker = dict(fwd=30, bwd=15, acc=5, rc=10)
        for graph in (False, True):
            native = [
                attribute.summarize(
                    _trace(self.tmp / f"n{i}.json.gz", [t, t], graph, nat_names)
                )
                for i, t in enumerate(nat)
            ]
            kernels = [
                attribute.summarize(
                    _trace(self.tmp / f"k{i}.json.gz", [ker, ker], graph, ker_names)
                )
                for i in range(2)
            ]
            o = native[0]["overrides"]["swiglu"]
            self.assertEqual(
                o["kernels_fwd"], {mul: {"ms": [0.1, 0.1], "calls": [1, 1]}}, graph
            )
            r = attribute.compare(native, kernels, {"swiglu"})["overrides"]["swiglu"]
            got = [
                (k["side"], k["phase"], k["name"], k["ms"], k["calls"])
                for k in r["kernels"]
            ]
            self.assertEqual(
                got,
                [
                    ("native", "fwd", mul, 0.11, 1.0),
                    ("native", "bwd", "mul_backward", 0.04, 1.0),
                    ("native", "rc", mul, 0.02, 1.0),
                    ("kernel", "fwd", "_forward_kernel", 0.03, 1.0),
                    ("kernel", "bwd", "_backward_kernel", 0.015, 1.0),
                    ("kernel", "rc", "_forward_kernel", 0.01, 1.0),
                ],
                graph,
            )
            for side, p, _, ms, _ in got:
                self.assertAlmostEqual(ms, r[f"{side}_{p}_ms"], msg=(graph, side, p))

    def test_kernels_past_the_top_merge(self):
        # Past KERNELS_TOP, the rest as one row with its count; a kernel one
        # run didn't run counts 0 there; a lone leftover keeps its own row.
        top = attribute.KERNELS_TOP

        def run(n, skip=None):
            ks = {
                f"k{i:02d}": {"ms": [float(i), float(i)], "calls": [2, 2]}
                for i in range(n)
                if i != skip
            }
            return {"overrides": {"x": {"kernels_fwd": ks}}}

        with mock.patch.object(attribute, "KERNELS_TOP", 8):
            rows = attribute._kernels([run(12), run(12, skip=11)], "x", "native", "fwd")
        # k11 ran in one run of two: half its time and launches
        self.assertEqual(
            [(r["name"], r["ms"], r["calls"]) for r in rows],
            [(f"k{i:02d}", float(i), 2.0) for i in (10, 9, 8, 7, 6)]
            + [("k11", 5.5, 1.0), ("k05", 5.0, 2.0), ("k04", 4.0, 2.0)]
            + [("other kernels (4)", 6.0, 8.0)],
        )
        self.assertEqual(
            (rows[-1]["side"], rows[-1]["phase"], rows[-1]["other"]),
            ("native", "fwd", 4),
        )
        self.assertAlmostEqual(sum(r["ms"] for r in rows), sum(range(11)) + 5.5)
        rows = attribute._kernels([run(top + 1)], "x", "kernel", "bwd")
        self.assertEqual(rows, [])  # no backward kernels
        rows = attribute._kernels([run(top + 1)], "x", "kernel", "fwd")
        self.assertEqual(len(rows), top + 1)
        self.assertNotIn("other", rows[-1])

    def test_attribute_case_reads_the_timing_runs(self):
        case = self.tmp / "case"
        steps = {
            "native": dict(fwd=100, bwd=40, acc=10, rc=20),
            "native.rep2": dict(fwd=120, bwd=40, acc=10, rc=20),
            "all": dict(fwd=30, bwd=15, acc=5, rc=0),
            "all.rep2": dict(fwd=30, bwd=15, acc=5, rc=0),
        }
        for run_name, t in steps.items():
            d = case / run_name
            d.mkdir(parents=True)
            _trace(d / "trace.json.gz", [t])
            meta = {"graphs": False, "gpu_uuid": "GPU-a", "kernels": {"swiglu": "x"}}
            (d / "e2e.json").write_text(json.dumps(meta))
        cmp = attribute.attribute_case(case, called=["swiglu"], graphs=False)
        self.assertEqual(
            cmp["runs"],
            {"native": ["native", "native.rep2"], "all": ["all", "all.rep2"]},
        )
        self.assertEqual(cmp["pairing"], "same_gpu")
        self.assertAlmostEqual(cmp["overrides"]["swiglu"]["saved_ms"], 0.125)
        # the host-sync rule reads the first pair: 0.07 of 0.481 ms > 1%
        self.assertEqual(list(cmp["only_runs"]), ["swiglu"])
        self.assertEqual(json.loads((case / "attribution.json").read_text()), cmp)
        # the kernels behind each side's phases, in attribution.json too
        self.assertEqual(
            [
                (k["side"], k["phase"], k["ms"])
                for k in cmp["overrides"]["swiglu"]["kernels"]
            ],
            [("native", "fwd", 0.11), ("native", "bwd", 0.04), ("native", "rc", 0.02)]
            + [
                ("kernel", "fwd", 0.03),
                ("kernel", "bwd", 0.015),
                ("kernel", "rc", 0.0),
            ],
        )
        # before the repeats: the first pair alone
        for run_name in ("native.rep2", "all.rep2"):
            (case / run_name / "trace.json.gz").unlink()
        cmp = attribute.attribute_case(case, called=["swiglu"], graphs=False)
        self.assertEqual(cmp["runs"], {"native": ["native"], "all": ["all"]})
        # no profiled step on a side: why, from the run
        (case / "native" / "trace.json.gz").unlink()
        (case / "native" / "e2e.json").write_text(
            json.dumps({"profile_skipped": "no CUDA graph annotations"})
        )
        with self.assertRaisesRegex(ValueError, "native runs .no CUDA graph"):
            attribute.attribute_case(case, called=["swiglu"], graphs=True)

    def test_only_runs(self):
        cmp = {
            "host_sync_pct": 0.5,
            "overrides": {"a": {"queued_pct": 95.0}, "b": {"queued_pct": 30.0}},
        }
        called = ["a", "b", "c"]
        # graphs on: the replay has no host in the way
        self.assertEqual(
            attribute.only_runs(cmp, called, graphs=True), {"c": "not in the profiles"}
        )
        # graphs off: the override whose kernels the host bounded
        self.assertEqual(
            set(attribute.only_runs(cmp, called, graphs=False)), {"b", "c"}
        )
        # graphs off with a host sync: every one
        cmp["host_sync_pct"] = 2.0
        why = attribute.only_runs(cmp, called, graphs=False)
        self.assertEqual(set(why), set(called))
        self.assertTrue(why["a"].startswith("host sync"))


if __name__ == "__main__":
    unittest.main()
