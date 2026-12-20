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
    def __init__(self) -> None:
        self.enabled = os.environ.get("E2E_GATE", "1") != "0"
        self._main = self._turnstile = None
        if not self.enabled:
            return
        d = Path(os.environ.get("E2E_LOCK_DIR", "/tmp/e2e_locks"))
        d.mkdir(parents=True, exist_ok=True)
        self._main = open(d / "gate.lock", "a")
        self._turnstile = open(d / "turnstile.lock", "a")

    def startup(self) -> None:
        """Exclusive: no other run is in its timed steps or starting up."""
        if not self.enabled:
            return
        fcntl.flock(self._turnstile, fcntl.LOCK_EX)  # new timed phases wait behind us
        fcntl.flock(self._main, fcntl.LOCK_EX)
        fcntl.flock(self._turnstile, fcntl.LOCK_UN)

    def timed(self) -> None:
        """Shared with other runs' timed steps, after any waiting startup."""
        if not self.enabled:
            return
        fcntl.flock(self._main, fcntl.LOCK_UN)
        fcntl.flock(self._turnstile, fcntl.LOCK_EX)
        fcntl.flock(self._turnstile, fcntl.LOCK_UN)
        fcntl.flock(self._main, fcntl.LOCK_SH)

    def release(self) -> None:
        if self.enabled:
            fcntl.flock(self._main, fcntl.LOCK_UN)
