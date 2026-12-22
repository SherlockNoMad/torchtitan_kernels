# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/run.py's scheduling: a case's runs in A/B/A order on one
GPU (one picker call per case), longest cases first, resume, retries. CPU
only: run_one (or the process it starts) is mocked."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

import run  # noqa: E402

A, B = "llama3_8b", "qwen3_14b"


def _ok(run_name, steps=13, calls=None, gpu="5", neighbors=0):
    """A completed run as run_one returns it."""
    return {
        "run": run_name,
        "error": None,
        "graphs": True,
        "max_docs": None,
        "gpu_index": gpu,
        "kernels": {"k1": "x", "k2": "y"},
        "steps_requested": steps,
        "steps": [
            {
                "ms": 100.0,
                "calls": calls or {},
                "gpu_neighbors": neighbors,
                "max_allocated_gib": 1.0,
                "max_reserved_gib": 1.0,
                "tokens": 1,
            }
            for _ in range(steps)
        ],
    }


class FakeRunOne:
    """run_one: records each call, returns a completed run (``all`` calls
    k1 and a declared point without a kernel), or ``results[run]``."""

    def __init__(self, results=None):
        self.calls = []
        self.results = results or {}

    def __call__(self, case_id, run_name, out_root, steps, gpu, **kw):
        self.calls.append(dict(kw, case=case_id, run=run_name, gpu=gpu, steps=steps))
        if run_name in self.results:
            r = self.results[run_name]
            return r.pop(0) if isinstance(r, list) else r
        calls = {"k1": 4, "k2": 0, "no_kernel_point": 2} if run_name == "all" else None
        return _ok(run_name, calls=calls)


class TestCaseSequence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.log = []

    def _seq(self, fake, **kw):
        with mock.patch.object(run, "run_one", fake):
            return run.case_sequence(
                A, self.out, steps=13, gpu="5", log=self.log.append, lane="5", **kw
            )

    def test_aba_order_on_one_gpu(self):
        fake = FakeRunOne()
        order = self._seq(fake)
        want = [
            "native",
            "all",
            "native-det",
            "all-det",
            "only:k1",
            "all.rep2",
            "native.rep2",
        ]
        self.assertEqual(order, want)
        self.assertEqual([c["run"] for c in fake.calls], want)
        for c in fake.calls:
            self.assertEqual((c["gpu"], c["picker"]), ("5", False))  # no per-run picker
        # native picks the graphs mode; the rest, native's repeat too, reuse it
        self.assertEqual([c["mode"] for c in fake.calls], [None] + [(True, None)] * 6)

    def test_timing_only_extra_runs_and_no_attribution(self):
        order = self._seq(FakeRunOne(), timing_only=True, extra_runs=("except:k1",))
        self.assertEqual(
            order, ["native", "all", "only:k1", "except:k1", "all.rep2", "native.rep2"]
        )
        order = self._seq(FakeRunOne(), attribution=False)
        self.assertEqual(
            order, ["native", "all", "native-det", "all-det", "all.rep2", "native.rep2"]
        )

    def test_a_failed_native_stops_the_case(self):
        fake = FakeRunOne({"native": dict(_ok("native"), error="exit 1")})
        self.assertEqual(self._seq(fake), ["native"])

    def test_a_failed_all_runs_no_repeat(self):
        fake = FakeRunOne({"all": dict(_ok("all"), error="exit 1")})
        self.assertEqual(self._seq(fake), ["native", "all", "native-det", "all-det"])

    def test_repeat_names(self):
        self.assertEqual(run.run_parts("native.rep2"), ("native", False, 2))
        self.assertEqual(run.run_parts("all-det"), ("all", True, 1))
        self.assertEqual(run.run_parts("only:k1"), ("only:k1", False, 1))
        self.assertEqual(run.run_dir(self.out, A, "only:k1"), self.out / A / "only_k1")

    def test_a_shared_gpu_run_is_set_aside_and_run_again(self):
        fake = FakeRunOne({"all.rep2": [_ok("all.rep2", neighbors=1), _ok("all.rep2")]})
        (self.out / A / "all.rep2").mkdir(parents=True)
        self._seq(fake)
        self.assertEqual([c["run"] for c in fake.calls].count("all.rep2"), 2)
        self.assertTrue((self.out / A / "all.rep2.shared1").is_dir())
        self.assertTrue(any("retry" in m and "all.rep2" in m for m in self.log))

    def test_out_of_memory_is_retried(self):
        oom = dict(_ok("native"), error="exit 1: out of memory (see run_graphs1.log)")
        fake = FakeRunOne({"native": [oom, _ok("native")]})
        self.assertEqual(self._seq(fake)[0], "native")
        self.assertEqual([c["run"] for c in fake.calls][:2], ["native", "native"])


class TestScheduling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"
        # No priority cases unless a test sets them: the order is the tests'.
        patcher = mock.patch.object(run, "PRIORITY_CASES", [])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_one_picker_call_holds_the_gpu_for_a_whole_case(self):
        never = mock.Mock(side_effect=AssertionError("the driver ran a run itself"))
        done = subprocess.CompletedProcess([], 0)
        with (
            mock.patch.dict(os.environ, {"E2E_GPU_RUN": "/opt/gpu_run.sh --x"}),
            mock.patch.object(run, "run_one", never),
            mock.patch.object(run.subprocess, "run", return_value=done) as sp,
        ):
            run.main(
                [str(self.out), "--cases", f"{A},{B}", "--gpus", "0,1", "--steps", "9"]
            )
        cmds = [c.args[0] for c in sp.call_args_list]
        self.assertEqual(len(cmds), 2)  # one per case
        for cmd in cmds:
            self.assertEqual(cmd[:3], ["/opt/gpu_run.sh", "--x", sys.executable])
            self.assertTrue(cmd[3].endswith("run.py"))
            self.assertIn("--case-worker", cmd)
            self.assertEqual(cmd[cmd.index("--steps") + 1], "9")
        self.assertEqual(
            sorted(c[c.index("--case-worker") + 1] for c in cmds), sorted([A, B])
        )

    def test_the_case_worker_runs_every_run_on_its_gpu(self):
        fake = FakeRunOne()
        env = {"E2E_GPU_RUN": "/opt/gpu_run.sh", "CUDA_VISIBLE_DEVICES": "3"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(run, "run_one", fake),
            mock.patch.object(
                run.subprocess, "run", side_effect=AssertionError("nested picker call")
            ),
        ):
            run.main([str(self.out), "--case-worker", A, "--gpu-wait", "30"])
        self.assertEqual(len(fake.calls), 7)
        for c in fake.calls:
            # gpu None: the CUDA_VISIBLE_DEVICES the picker set, inherited
            self.assertEqual(
                (c["case"], c["gpu"], c["picker"], c["gpu_wait_s"]),
                (A, None, False, 30.0),
            )
        self.assertIn("gpu3 start", (self.out / "progress.txt").read_text())

    def test_lanes_without_a_picker_run_a_case_per_gpu_longest_first(self):
        fake = FakeRunOne()
        estimate = Path(self.out.parent) / "prev.json"
        estimate.write_text(
            json.dumps(
                {"cases": [{"case": A, "wall_s": 100.0}, {"case": B, "wall_s": 900.0}]}
            )
        )
        env = dict(os.environ)
        env.pop("E2E_GPU_RUN", None)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(run, "run_one", fake),
        ):
            run.main(
                [
                    str(self.out),
                    "--cases",
                    f"{A},{B}",
                    "--gpus",
                    "6",
                    "--estimate",
                    str(estimate),
                ]
            )
        self.assertEqual([c["case"] for c in fake.calls], [B] * 7 + [A] * 7)
        self.assertTrue(all(c["gpu"] == "6" and not c["picker"] for c in fake.calls))
        self.assertTrue(
            (self.out / "progress.txt").read_text().rstrip().endswith("ALL DONE")
        )

    def test_per_run_scheduling_behind_a_flag(self):
        fake = FakeRunOne()
        env = dict(os.environ)
        env.pop("E2E_GPU_RUN", None)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(run, "run_one", fake),
            mock.patch.object(run, "PRIORITY_CASES", [A]),
        ):
            run.main([str(self.out), "--cases", f"{B},{A}", "--gpus", "6", "--per-run"])
        # Every run of the priority case before the other case's.
        self.assertEqual([c["case"] for c in fake.calls], [A] * 5 + [B] * 5)
        runs = [c["run"] for c in fake.calls[:5]]
        self.assertEqual(
            sorted(runs), sorted(["native", "all", "native-det", "all-det", "only:k1"])
        )
        self.assertTrue(all(c["picker"] for c in fake.calls))

    def test_cases_default_to_the_priority_list(self):
        env = dict(os.environ)
        env.pop("E2E_GPU_RUN", None)
        for argv, want in (([], {B}), (["--cases", "all"], set(run.BY_ID))):
            fake = FakeRunOne()
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(run, "run_one", fake),
                mock.patch.object(run, "PRIORITY_CASES", [B]),
            ):
                run.main([str(self.out), "--gpus", "6", "--timing-only", *argv])
            self.assertEqual({c["case"] for c in fake.calls}, want)

    def test_order_cases(self):
        prev = Path(self.out.parent) / "prev.json"
        prev.write_text(
            json.dumps(
                {
                    "cases": [
                        {"case": A, "wall_s": 300.0},
                        # older JSON: no wall_s, from its step times
                        {
                            "case": B,
                            "native": {"step_ms_all": [60000.0]},
                            "kernels": {"step_ms_all": [50000.0]},
                        },
                    ]
                }
            )
        )
        big, small = "deepseek_v3_671b_pp_last", "muse_glimmer_30b"
        # Cases the estimate doesn't know go first, in static order.
        self.assertEqual(run.order_cases([A, small, B, big], prev), [big, small, B, A])
        self.assertEqual(
            run.order_cases([small, A, big]), [big, small, A]
        )  # 671/4 > 30 > 8
        # The priority cases first, each part longest first.
        with mock.patch.object(run, "PRIORITY_CASES", [A, small]):
            self.assertEqual(
                run.order_cases([A, small, B, big], prev), [small, A, big, B]
            )

    def test_static_size(self):
        size = lambda c: run._static_size(run.BY_ID[c])
        self.assertEqual(size("qwen3_8_2_4t_a95b_dist_moe_tp4_ep64"), 2400.0)
        self.assertEqual(size("deepseek_v3_671b_pp_last"), 671 / 4)
        self.assertEqual(size("flux_flux_dev"), 30.0)  # no size in the name


class TestRunOneResume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        env = {"E2E_TORCHTITAN": tmp.name, "E2E_GPU_RUN": "/opt/gpu_run.sh"}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _done(self, name, res):
        d = run.run_dir(self.out, A, name)
        d.mkdir(parents=True)
        (d / "e2e.json").write_text(json.dumps(res))

    def test_a_completed_run_is_kept(self):
        self._done("native.rep2", _ok("native.rep2"))
        with mock.patch.object(
            run.subprocess, "run", side_effect=AssertionError("ran again")
        ):
            res = run.run_one(A, "native.rep2", self.out, 13, None, picker=False)
        self.assertEqual(res["run"], "native.rep2")

    def test_a_failed_run_runs_again_on_the_given_gpu(self):
        self._done("all", dict(_ok("all"), error="exit 1"))
        with mock.patch.object(
            run.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
        ) as sp:
            run.run_one(
                A,
                "all.rep2",
                self.out,
                13,
                "4",
                mode=(True, None),
                picker=False,
                gpu_wait_s=12,
            )
            run.run_one(A, "all", self.out, 13, "4", mode=(True, None), picker=False)
        launches = [c for c in sp.call_args_list if "env" in c.kwargs]  # not git's
        cmd, env = launches[0].args[0], launches[0].kwargs["env"]
        self.assertNotIn("/opt/gpu_run.sh", cmd)  # no picker: the case holds the GPU
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4")
        self.assertEqual(env["E2E_VARIANT"], "all")  # a repeat runs its variant
        self.assertEqual(env["E2E_DETERMINISTIC"], "0")
        self.assertEqual(env["E2E_GPU_WAIT_S"], "12")
        self.assertEqual(json.loads(env["E2E_META"])["repeat"], 2)
        self.assertEqual(len(launches), 2)  # the failed all ran again

    def _failing_launch(self, first_log):
        """subprocess.run for run_one: the first launch writes ``first_log``
        and exits 1; later launches succeed."""
        launches = []

        def launch(cmd, **kw):
            if "env" not in kw:  # git, for the commit in the run's metadata
                return subprocess.CompletedProcess(cmd, 0, stdout="")
            launches.append(kw["env"])
            if len(launches) == 1:
                kw["stdout"].write(first_log)
                return subprocess.CompletedProcess(cmd, 1)
            return subprocess.CompletedProcess(cmd, 0)

        return launches, launch

    def test_out_of_memory_keeps_graphs_on(self):
        # Another job's memory on the GPU: no fallback to graphs off; the
        # error goes back to run_with_retries, which runs it again.
        launches, launch = self._failing_launch(
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
        )
        with mock.patch.object(run.subprocess, "run", side_effect=launch):
            res = run.run_one(A, "native", self.out, 13, "4", picker=False)
        self.assertEqual([e["E2E_GRAPHS"] for e in launches], ["1"])
        self.assertTrue(res["graphs"])
        self.assertIn("out of memory", res["error"])
        self.assertNotIn("graphs_fallback", res)

    def test_a_graphs_failure_falls_back_to_graphs_off(self):
        launches, launch = self._failing_launch(
            "ValueError: Accelerator graph tensor inputs must keep the same shape\n"
        )
        with mock.patch.object(run.subprocess, "run", side_effect=launch):
            res = run.run_one(A, "native", self.out, 13, "4", picker=False)
        self.assertEqual([e["E2E_GRAPHS"] for e in launches], ["1", "0"])
        self.assertFalse(res["graphs"])
        self.assertIsNone(res["error"])
        self.assertEqual(len(res["graphs_fallback"]), 1)

    def test_out_of_memory_runs_again_with_graphs(self):
        launches, launch = self._failing_launch("CUDA out of memory\n")
        with (
            mock.patch.object(run.subprocess, "run", side_effect=launch),
            mock.patch.object(run, "SHARED_RETRIES", 1),
        ):
            res = run.run_with_retries(
                A, "native", self.out, 13, "4", None, lambda m: None, "4", picker=False
            )
        self.assertEqual([e["E2E_GRAPHS"] for e in launches], ["1", "1"])
        self.assertTrue(res["graphs"])
        self.assertIsNone(res["error"])
        self.assertTrue(run.run_dir(self.out, A, "native.shared1").is_dir())

    def test_the_per_run_picker(self):
        with mock.patch.object(
            run.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
        ) as sp:
            run.run_one(A, "native", self.out, 13, "4", mode=(True, None))
        launch = next(c for c in sp.call_args_list if "env" in c.kwargs)
        self.assertEqual(launch.args[0][0], "/opt/gpu_run.sh")


if __name__ == "__main__":
    unittest.main()
