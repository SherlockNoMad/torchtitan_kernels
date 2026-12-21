# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""benchmarks/e2e/e2e_host.py's StartupGate: startups share it, the timed
steps of a graphs-off run hold it exclusively, a graphs-on run's timed steps
hold nothing. CPU only: file locks in a temporary directory."""

import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "e2e"))

from e2e_host import StartupGate  # noqa: E402


def _in_thread(fn) -> threading.Thread:
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


def _stress_proc(lock_dir: str, log: str, seed: int, runs: int) -> None:
    """One lane: ``runs`` runs, each a startup then a timed phase, graphs on
    or off at random; every phase's interval appended to ``log``."""
    os.environ["E2E_LOCK_DIR"] = lock_dir
    os.environ["E2E_GATE"] = "1"
    rng = random.Random(seed)
    for _ in range(runs):
        gate = StartupGate()  # one per run, as one per process
        graphs = rng.random() < 0.5
        gate.startup()
        t0 = time.monotonic()
        time.sleep(rng.uniform(0.002, 0.02))
        t1 = time.monotonic()
        gate.timed(graphs)
        t2 = time.monotonic()
        time.sleep(rng.uniform(0.002, 0.02))
        t3 = time.monotonic()
        gate.release()
        with open(log, "a") as f:
            f.write(
                json.dumps({"startup": [t0, t1], "timed": [t2, t3], "graphs": graphs})
                + "\n"
            )


class TestStartupGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        patcher = mock.patch.dict(
            os.environ, {"E2E_LOCK_DIR": self.dir, "E2E_GATE": "1"}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _gate(self) -> StartupGate:
        g = StartupGate()
        self.addCleanup(g.release)
        return g

    def test_graphs_on_timed_steps_let_startups_run(self):
        a, b = self._gate(), self._gate()
        a.startup()
        a.timed(True)
        t = _in_thread(b.startup)
        t.join(2)
        self.assertFalse(t.is_alive(), "a startup waited for a graphs-on timed phase")

    def test_graphs_off_timed_steps_hold_off_startups(self):
        a, b = self._gate(), self._gate()
        a.startup()
        a.timed(False)
        t = _in_thread(b.startup)
        t.join(0.3)
        self.assertTrue(t.is_alive(), "a startup overlapped a graphs-off timed phase")
        a.release()
        t.join(2)
        self.assertFalse(t.is_alive())

    def test_graphs_off_timed_steps_wait_for_startups(self):
        a, b = self._gate(), self._gate()
        a.startup()
        b.startup()  # startups share the gate
        t = _in_thread(lambda: b.timed(False))
        t.join(0.3)
        self.assertTrue(t.is_alive(), "graphs-off timed steps overlapped a startup")
        a.timed(True)  # a leaves its startup
        t.join(2)
        self.assertFalse(t.is_alive())

    def test_graphs_off_timed_phases_exclude_each_other(self):
        a, b = self._gate(), self._gate()
        a.timed(False)
        t = _in_thread(lambda: b.timed(False))
        t.join(0.3)
        self.assertTrue(t.is_alive(), "two graphs-off timed phases overlapped")
        a.release()
        t.join(2)
        self.assertFalse(t.is_alive())

    def test_a_graphs_on_timed_phase_overlaps_a_graphs_off_one(self):
        a, b = self._gate(), self._gate()
        a.timed(False)
        t = _in_thread(lambda: b.timed(True))
        t.join(2)
        self.assertFalse(t.is_alive())

    def test_a_waiting_timed_phase_goes_before_new_startups(self):
        a, b, c = self._gate(), self._gate(), self._gate()
        a.startup()
        b.startup()
        order = []
        tb = _in_thread(lambda: (b.timed(False), order.append("b")))
        time.sleep(0.2)  # b waits for a, holding the turnstile
        tc = _in_thread(lambda: (c.startup(), order.append("c")))
        tc.join(0.3)
        self.assertTrue(
            tc.is_alive(), "a new startup went before a waiting timed phase"
        )
        a.release()
        tb.join(2)
        self.assertEqual(order, ["b"])
        b.release()
        tc.join(2)
        self.assertEqual(order, ["b", "c"])

    def test_disabled(self):
        with mock.patch.dict(os.environ, {"E2E_GATE": "0"}):
            a, b = StartupGate(), StartupGate()
        a.startup()
        a.timed(False)
        b.startup()
        b.timed(False)
        a.release()
        b.release()

    def test_stress_no_startup_overlaps_a_graphs_off_timed_phase(self):
        """6 lanes x 4 runs: no startup overlaps a graphs-off timed phase, no
        two graphs-off timed phases overlap, and nothing deadlocks."""
        log = os.path.join(self.dir, "intervals.jsonl")
        # Each lane a fresh interpreter, as each run is its own process.
        lane = (
            "import sys; sys.path.insert(0, sys.argv[1]); import test_e2e_host as t; "
            "t._stress_proc(sys.argv[2], sys.argv[3], int(sys.argv[4]), 4)"
        )
        here = str(Path(__file__).resolve().parent)
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", lane, here, self.dir, log, str(seed)]
            )
            for seed in range(6)
        ]
        stuck = []
        for p in procs:
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                stuck.append(p)
        for p in stuck:
            p.kill()
            p.wait()
        self.assertEqual(stuck, [], "deadlock: lanes still waiting after 60 s")
        self.assertEqual([p.returncode for p in procs], [0] * 6)
        runs = [json.loads(line) for line in Path(log).read_text().splitlines()]
        self.assertEqual(len(runs), 24)
        overlap = lambda x, y: x[0] < y[1] and y[0] < x[1]
        exclusive = [r["timed"] for r in runs if not r["graphs"]]
        for t in exclusive:
            for r in runs:
                self.assertFalse(
                    overlap(t, r["startup"]),
                    "a startup overlapped graphs-off timed steps",
                )
            others = [u for u in exclusive if u is not t]
            self.assertFalse(
                any(overlap(t, u) for u in others), "graphs-off timed phases overlapped"
            )


if __name__ == "__main__":
    unittest.main()
