# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host-side isolation for e2e timing.

Cases with accelerator graphs off are host-bound: the step time follows how fast
the main thread runs, which suffers when it migrates across NUMA nodes or when
another run on the machine is starting up (model build, compile workers, the
first steps). Two measures:

- ``pin_to_gpu_numa_node``: this process's threads run on the CPUs of its GPU's
  NUMA node (``E2E_PIN=0`` disables).
- ``StartupGate``: a machine-wide reader-writer lock (``E2E_LOCK_DIR``, default
  ``/tmp/e2e_locks``; ``E2E_GATE=0`` disables). Startups (process start through
  the warm-up steps) share it; the timed steps of a run with graphs off hold it
  exclusively, so they overlap no startup and no other graphs-off timed phase.
  The timed steps of a run with graphs on hold nothing: the GPU replays the
  graphs, and a busy host doesn't move their time.
"""

import fcntl
import os
import subprocess
from pathlib import Path

#: Steps before the timed ones (warm-up and accelerator-graph capture).
WARMUP_STEPS = 3


def _cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def pin_to_gpu_numa_node() -> str | None:
    """Pins every thread of this process to the CPUs of the NUMA node of the GPU
    it runs on (the first visible one), before CUDA initializes. Returns what it
    did, or None."""
    if os.environ.get("E2E_PIN", "1") == "0":
        return None
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        bus = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    gpu,
                    "--query-gpu=pci.bus_id",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            .stdout.strip()
            .lower()
        )
        # nvidia-smi: 00000009:06:00.0; sysfs: 0009:06:00.0
        domain, rest = bus.split(":", 1)
        node = int(
            Path(
                f"/sys/bus/pci/devices/{int(domain, 16):04x}:{rest}/numa_node"
            ).read_text()
        )
        if node < 0:
            return None
        cpus = _cpulist(
            Path(f"/sys/devices/system/node/node{node}/cpulist").read_text()
        )
        cpus &= os.sched_getaffinity(0)
        if not cpus:
            return None
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), cpus)
            except OSError:
                pass
        return f"NUMA node {node} ({len(cpus)} CPUs)"
    except Exception:
        return None


class StartupGate:
    """Keeps runs' startups away from host-bound timed steps, host-wide.

    A reader-writer lock: a startup (model build, warm-up and graph capture:
    CPU-heavy) is a reader, the timed phase of a run with accelerator graphs
    off a writer. So startups overlap each other, and a graphs-off timed
    phase overlaps no startup and no other graphs-off timed phase. A
    graphs-on timed phase leaves the lock: its steps replay graphs, which a
    busy host doesn't slow, so other runs may start up meanwhile.

    A turnstile queues arrivals, so a waiting writer holds off new readers
    and neither side starves. Deadlock-free: a run takes the turnstile before
    the lock, never the other way around, and never waits on the lock while
    holding it (``timed`` leaves the reader side first).
    """

    def __init__(self) -> None:
        self.enabled = os.environ.get("E2E_GATE", "1") != "0"
        self._turnstile = self._lock = None
        if not self.enabled:
            return
        d = Path(os.environ.get("E2E_LOCK_DIR", "/tmp/e2e_locks"))
        d.mkdir(parents=True, exist_ok=True)
        # New lock names for each protocol: runs of an older version share no
        # lock with this one, so don't mix versions on one host.
        self._turnstile = open(d / "gate3_turnstile.lock", "a")
        self._lock = open(d / "gate3_rw.lock", "a")

    def _take(self, kind: int) -> None:
        fcntl.flock(self._turnstile, fcntl.LOCK_EX)  # later arrivals queue behind us
        try:
            fcntl.flock(self._lock, kind)
        finally:
            fcntl.flock(self._turnstile, fcntl.LOCK_UN)

    def startup(self) -> None:
        """Wait until no graphs-off run is in its timed steps; other startups,
        and graphs-on timed steps, may run."""
        if self.enabled:
            self._take(fcntl.LOCK_SH)

    def timed(self, graphs: bool) -> None:
        """Leave the startup side. With graphs off (host-bound), wait until no
        run is starting up or in graphs-off timed steps, and hold the lock
        through the timed steps; with graphs on, hold nothing."""
        if not self.enabled:
            return
        fcntl.flock(self._lock, fcntl.LOCK_UN)
        if not graphs:
            self._take(fcntl.LOCK_EX)

    def release(self) -> None:
        if self.enabled:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
