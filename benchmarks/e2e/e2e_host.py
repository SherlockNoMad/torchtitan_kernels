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
  ``/tmp/e2e_locks``; ``E2E_GATE=0`` disables). A run holds it exclusively from
  its start through its warm-up steps and shared through its timed steps, so no
  timed step overlaps another run's startup; a waiting startup goes before new
  timed phases.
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
    """Keeps runs' startups away from other runs' timed steps, host-wide.

    A startup (model build, warm-up and graph capture: CPU-heavy) never overlaps
    another run's timed steps, which it would slow. Startups may overlap each
    other, and timed steps may overlap each other (each run has its own GPU). A
    turnstile queues whichever side arrives, so neither starves the other.
    """

    def __init__(self) -> None:
        self.enabled = os.environ.get("E2E_GATE", "1") != "0"
        self._turnstile = self._starting = self._timed = None
        if not self.enabled:
            return
        d = Path(os.environ.get("E2E_LOCK_DIR", "/tmp/e2e_locks"))
        d.mkdir(parents=True, exist_ok=True)
        # New lock names: a run with the older, exclusive gate shares no lock with
        # this one, so don't mix the two on one host.
        self._turnstile = open(d / "gate2_turnstile.lock", "a")
        self._starting = open(d / "gate2_starting.lock", "a")
        self._timed = open(d / "gate2_timed.lock", "a")

    def _enter(self, mine, other) -> None:
        fcntl.flock(self._turnstile, fcntl.LOCK_EX)  # later arrivals queue behind us
        fcntl.flock(mine, fcntl.LOCK_SH)
        fcntl.flock(other, fcntl.LOCK_EX)  # wait for the other side to drain
        fcntl.flock(other, fcntl.LOCK_UN)
        fcntl.flock(self._turnstile, fcntl.LOCK_UN)

    def startup(self) -> None:
        """Wait until no run is in its timed steps; other startups may run."""
        if self.enabled:
            self._enter(self._starting, self._timed)

    def timed(self) -> None:
        """Leave the startup side; wait until no run is starting up."""
        if self.enabled:
            fcntl.flock(self._starting, fcntl.LOCK_UN)
            self._enter(self._timed, self._starting)

    def release(self) -> None:
        if self.enabled:
            fcntl.flock(self._starting, fcntl.LOCK_UN)
            fcntl.flock(self._timed, fcntl.LOCK_UN)
