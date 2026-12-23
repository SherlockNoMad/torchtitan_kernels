# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Each override's gain from the profiled steps of a case's timing runs.

    python benchmarks/e2e/attribute.py OUT/<case>

Each timing run (``native``, ``all``, ``all.rep2``, ``native.rep2``) profiles
run.py's ``PROFILE_STEPS`` steps after its timed ones (``trace.json.gz``): with
accelerator graphs on, a replay of the graph captured in the warm-up. Every
call of a declared function is tagged ``ko::<name>`` by torchtitan's
``kernel_override`` (SherlockNoMad/torchtitan#42): native's code in the native
runs, the bound kernel in the all runs. Per
override and profiled step this counts the device time of the kernels (and
memcpy/memset) its tags cover, by phase:

- forward: kernels launched inside a ``ko::<name>`` range, or replayed with a
  ``{"name": "ko::<name>"}`` graph annotation;
- backward: kernels launched inside a ``ko::<name>:bwd`` range (the backward
  of an autograd node the call created, bracketed by hooks), or replayed
  with that annotation and ``autograd_phase: backward``;
- recompute: kernels of a call made inside backward (activation remat's
  replay): a ``ko::<name>:rc`` range, or the annotation with ``phase: rc``.

An eager kernel is matched to its launch (runtime or driver API call, so
Triton launches count too) by correlation id, and the innermost tag range
enclosing the launch on its thread decides; a replayed kernel carries its
graph node's annotation. Untagged device time is "unattributed". Per override,
side and phase, ``compare`` also lists the kernels behind the figure, by
their full names: device time and launches per step (the ``KERNELS_TOP``
longest, the rest as one row), so the kernel's forward and backward kernels
show apart from native's.

Saved time = native's device time minus the kernel's, as a share of native's
device-busy step; each side's figure is the mean over its runs' profiled
steps (every run profiles the same step, so the same data). Its noise is the
larger spread of the override's device time between the two native runs and
between the two all runs. It is the step time an override saves where the
step is device-bound. A step can gain less: with memory-bound kernels gone
the power-capped GPU lowers its clock, so the remaining kernels slow down
(README). Where the case runs without accelerator graphs, the host can bound
the step instead, and saved device time doesn't shorten it; ``only_runs``
names the overrides whose gain then needs a one-override run
(``QUEUED_MIN_PCT``, ``HOST_SYNC_MAX_PCT``).
"""

import argparse
import bisect
import collections
import gzip
import json
import statistics
import sys
from pathlib import Path
from typing import Any

_GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
_LAUNCH_CATS = ("cuda_runtime", "cuda_driver")
_PHASES = ("fwd", "bwd", "rc")
#: ``compare``'s per-kernel list keeps this many kernels per override, side and
#: phase, by device time; the rest merge into one "other kernels (k)" row.
KERNELS_TOP = 8
#: A kernel that starts this long after its launch waited behind other device
#: work: there the device, not the host, bounded the step (us).
_QUEUED_US = 50
#: Graphs off: an override whose native kernels queued for less of their device
#: time than this ran where the host bounded the step, so the device time its
#: kernels save needn't shorten it; its gain needs a one-override run. Profiled
#: overrides split into two groups: 92-100% queued (every override of six
#: cases, the vision encoder of a host-bound case aside) and 18-27% (that
#: encoder's), with no override in between.
QUEUED_MIN_PCT = 80.0
#: Graphs off: host time per step blocked on device work (synchronize calls,
#: copies to or from pageable memory) above this share of native's device-busy
#: step: the case has a host sync, and every override's gain needs a
#: one-override run. A copy that blocks only because the launch queue is full
#: (device to device) is no sync. Seen: under 0.1% in cases without one, 8%
#: where pageable copies stall the host mid-step.
HOST_SYNC_MAX_PCT = 1.0


def _events(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)["traceEvents"]


def summarize(path: Path) -> dict[str, Any]:
    """One profiled run, per profiled step (lists, in ms): each override's
    device time by phase, its queued device time and its calls, and by phase
    each kernel it ran (``kernels_<phase>``: name -> device time and launches
    per step); the step's device time, device-busy time and host time blocked
    on the device."""
    events = _events(path)
    steps = sorted(
        (e["ts"], e["ts"] + e["dur"])
        for e in events
        if e.get("ph") == "X"
        and e.get("cat") == "user_annotation"
        and e["name"].startswith("e2e_step#")
    )
    if not steps:
        raise ValueError(f"{path}: no e2e_step# range (not a profiled run?)")
    starts = [s[0] for s in steps]

    def step_of(ts: float) -> int | None:
        i = bisect.bisect_right(starts, ts) - 1
        return i if i >= 0 and ts <= steps[i][1] else None

    by_tid: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
    gpu: list[dict[str, Any]] = []
    copy_kind: dict[Any, str] = {}  # correlation -> "Memcpy DtoH (Device -> Pageable)"
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat in _GPU_CATS:
            gpu.append(e)
            if cat == "gpu_memcpy":
                copy_kind[e.get("args", {}).get("correlation")] = e["name"]
        elif cat == "user_annotation" or cat in _LAUNCH_CATS:
            by_tid[e["tid"]].append(e)
    for evs in by_tid.values():
        evs.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))

    # Each launch's step and innermost tag; calls; host syncs.
    n = len(steps)
    calls: collections.Counter = collections.Counter()  # (step, name, phase)
    sync_us = [0.0] * n
    launch: dict[Any, tuple[int, tuple[str, str] | None, float]] = {}
    for evs in by_tid.values():
        tags: list[tuple[float, tuple[str, str]]] = []  # (end, (name, phase))
        for e in evs:
            ts, name = e["ts"], e["name"]
            while tags and tags[-1][0] <= ts:
                tags.pop()
            step = step_of(ts)
            if e["cat"] in _LAUNCH_CATS:
                corr = e.get("args", {}).get("correlation")
                if step is None:
                    continue
                if "Synchronize" in name or "Pageable" in copy_kind.get(corr, ""):
                    sync_us[step] += e["dur"]
                if corr is not None:
                    launch[corr] = (step, tags[-1][1] if tags else None, ts)
            elif name.startswith("ko::"):
                ko, _, phase = name[4:].partition(":")
                tag = (ko, phase or "fwd")
                if step is not None and tag[1] != "bwd":
                    calls[(step, *tag)] += 1
                tags.append((ts + e["dur"], tag))

    dev: collections.Counter = collections.Counter()  # (step, name, phase) -> us
    # (step, name, phase, kernel name) -> us, and -> launches
    by_kernel: collections.Counter = collections.Counter()
    launches: collections.Counter = collections.Counter()
    eager: collections.Counter = collections.Counter()  # (step, name) -> us
    queued: collections.Counter = collections.Counter()  # (step, name) -> us
    total, attributed = [0.0] * n, [0.0] * n
    intervals: list[list[tuple[float, float]]] = [[] for _ in range(n)]
    unattributed: collections.Counter = collections.Counter()  # kernel name -> us
    graph_kernels = 0
    for e in gpu:
        args = e.get("args", {})
        hit = launch.get(args.get("correlation"))
        if hit is None:
            continue  # launched outside the profiled steps
        step, attr, launched = hit
        total[step] += e["dur"]
        intervals[step].append((e["ts"], e["ts"] + e["dur"]))
        replayed = bool(args.get("graph node id"))  # 0: launched eagerly
        graph_kernels += replayed
        if replayed:
            # the node's mark_kernels annotation, stamped at export
            ann = args.get("name")
            attr = None
            if isinstance(ann, str) and ann.startswith("ko::"):
                phase = args.get("phase", "fwd")
                if args.get("autograd_phase") == "backward":
                    phase = "bwd"
                attr = (ann[4:], phase)
        if attr is None:
            unattributed[e["name"]] += e["dur"]
            continue
        dev[(step, *attr)] += e["dur"]
        by_kernel[(step, *attr, e["name"])] += e["dur"]
        launches[(step, *attr, e["name"])] += 1
        attributed[step] += e["dur"]
        if not replayed:  # a replay's kernels don't queue behind their launch
            eager[(step, attr[0])] += e["dur"]
            if e["ts"] - launched > _QUEUED_US:
                queued[(step, attr[0])] += e["dur"]

    def busy(iv: list[tuple[float, float]]) -> float:
        out, cur_s, cur_e = 0.0, 0.0, None
        for s, t in sorted(iv):
            if cur_e is None or s > cur_e:
                out += 0.0 if cur_e is None else cur_e - cur_s
                cur_s, cur_e = s, t
            else:
                cur_e = max(cur_e, t)
        return out + (0.0 if cur_e is None else cur_e - cur_s)

    ms = lambda us: [round(x * 1e-3, 4) for x in us]  # noqa: E731
    names = sorted({k[1] for k in list(dev) + list(calls)})
    ran: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for _, name, phase, kname in by_kernel:
        ran[(name, phase)].add(kname)
    return {
        "steps": n,
        "graph_kernels": graph_kernels,
        # the step's host time: with the device behind, it finishes later
        "step_host_ms": ms([t - s for s, t in steps]),
        "device_ms": ms(total),
        "device_busy_ms": ms([busy(iv) for iv in intervals]),
        "attributed_ms": ms(attributed),
        "host_sync_ms": ms(sync_us),
        "unattributed_by_kernel_ms": {k: v * 1e-3 / n for k, v in unattributed.items()},
        "overrides": {
            name: {
                **{
                    f"calls_{p}": [calls[(k, name, p)] for k in range(n)]
                    for p in _PHASES
                },
                **{
                    f"device_{p}_ms": ms([dev[(k, name, p)] for k in range(n)])
                    for p in _PHASES
                },
                "eager_ms": ms([eager[(k, name)] for k in range(n)]),
                "queued_ms": ms([queued[(k, name)] for k in range(n)]),
                # unrounded: compare's per-kernel figures add up to device_<p>_ms
                **{
                    f"kernels_{p}": {
                        kname: {
                            "ms": [
                                by_kernel[(k, name, p, kname)] * 1e-3 for k in range(n)
                            ],
                            "calls": [launches[(k, name, p, kname)] for k in range(n)],
                        }
                        for kname in sorted(ran[(name, p)])
                    }
                    for p in _PHASES
                },
            }
            for name in names
        },
    }


def _device(o: dict[str, Any] | None, k: int) -> float:
    return sum(o[f"device_{p}_ms"][k] for p in _PHASES) if o else 0.0


def _per_run(runs: list[dict[str, Any]], name: str, field: str) -> list[float]:
    """An override's figure in each run, the mean over its profiled steps."""
    out = []
    for r in runs:
        o = r["overrides"].get(name)
        if field == "device":
            vals = [_device(o, k) for k in range(r["steps"])]
        else:
            vals = o[field] if o else [0.0] * r["steps"]
        out.append(statistics.fmean(vals))
    return out


def _kernels(
    runs: list[dict[str, Any]], name: str, side: str, phase: str
) -> list[dict[str, Any]]:
    """The kernels an override ran in one phase on one side: each one's device
    time and launches per step, the mean over the runs' profiled steps (0 in a
    run that didn't run it), the longest first; past ``KERNELS_TOP`` the rest
    as one "other kernels (k)" row (``other``: k). The rows add up to the
    side's ``<side>_<phase>_ms``."""
    mean = statistics.fmean
    per: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for r in runs:
        ks = (r["overrides"].get(name) or {}).get(f"kernels_{phase}", {})
        for kname, v in ks.items():
            per[kname][0] += mean(v["ms"]) / len(runs)
            per[kname][1] += mean(v["calls"]) / len(runs)
    ranked = sorted(per.items(), key=lambda kv: (-kv[1][0], kv[0]))
    rows = [(kname, ms, calls, None) for kname, (ms, calls) in ranked]
    if len(rows) > KERNELS_TOP + 1:  # a lone leftover keeps its own row
        rest = rows[KERNELS_TOP:]
        rows = rows[:KERNELS_TOP] + [
            (
                f"other kernels ({len(rest)})",
                sum(r[1] for r in rest),
                sum(r[2] for r in rest),
                len(rest),
            )
        ]
    out = []
    for kname, ms, calls, other in rows:
        row = {"side": side, "phase": phase, "name": kname}
        row.update(ms=round(ms, 4), calls=round(calls, 2))
        if other:
            row["other"] = other
        out.append(row)
    return out


def compare(
    native: list[dict[str, Any]], kernels: list[dict[str, Any]], bound: set[str]
) -> dict:
    """Per override bound in the all runs, from the profiled steps of the
    native runs (``summarize`` each) and of the all runs: native's device time
    and the kernel's, by phase and in total (``kernel_ms``), the saved time
    (ms, and % of native's device-busy step), each the mean over a side's
    runs; the saved time's
    noise (the larger spread, max - min, of the override's device time between
    the native runs and between the all runs; None with one run a side); the
    share of native's device time that queued behind other device work; and
    the kernels behind each side's phases (``kernels``: native's in the native
    runs, the override's in the all runs; ``_kernels``)."""
    steps = {r["steps"] for r in native + kernels}
    if len(steps) != 1:
        raise ValueError(f"the runs profiled different numbers of steps: {steps}")
    mean = statistics.fmean
    busy = mean(mean(r["device_busy_ms"]) for r in native)
    names = set().union(*(r["overrides"] for r in native + kernels))
    rows = {}
    for name in sorted(bound & names):
        nat, ker = _per_run(native, name, "device"), _per_run(kernels, name, "device")
        spreads = [max(v) - min(v) for v in (nat, ker) if len(v) > 1]
        eager = sum(_per_run(native, name, "eager_ms"))
        queued = sum(_per_run(native, name, "queued_ms"))
        saved = mean(nat) - mean(ker)
        rows[name] = {
            "calls_fwd": mean(_per_run(native, name, "calls_fwd")),
            "calls_rc": mean(_per_run(native, name, "calls_rc")),
            **{
                f"{side}_{p}_ms": mean(_per_run(runs, name, f"device_{p}_ms"))
                for side, runs in (("native", native), ("kernel", kernels))
                for p in _PHASES
            },
            "kernel_ms": mean(ker),
            "saved_ms": saved,
            "saved_pct": 100 * saved / busy if busy else None,
            "noise_ms": max(spreads) if spreads else None,
            # Where it is low, the host bounded these kernels (graphs off;
            # None for kernels replayed in a graph).
            "queued_pct": 100 * queued / eager if eager else None,
            "kernels": [
                k
                for side, runs in (("native", native), ("kernel", kernels))
                for p in _PHASES
                for k in _kernels(runs, name, side, p)
            ],
        }
    delta: collections.Counter = collections.Counter()
    for runs, sign in ((kernels, 1), (native, -1)):
        for r in runs:
            for k, v in r["unattributed_by_kernel_ms"].items():
                delta[k] += sign * v / len(runs)
    side = lambda runs: {  # noqa: E731
        k: mean(mean(r[k]) for r in runs)
        for k in ("device_ms", "device_busy_ms", "attributed_ms", "host_sync_ms")
    } | {
        "step_host_ms": [x for r in runs for x in r["step_host_ms"]],
        "graph_kernels": sum(r["graph_kernels"] for r in runs),
    }
    sync = [
        s / t
        for r in native
        for s, t in zip(r["host_sync_ms"], r["device_busy_ms"])
        if t
    ]
    return {
        "steps": steps.pop(),  # per run
        "native": side(native),
        "all": side(kernels),
        "host_sync_pct": 100 * mean(sync) if sync else 0.0,
        # unattributed device time that changed (all - native), largest first:
        # where an override's effect falls outside its own kernels
        "unattributed_delta_ms": dict(
            sorted(delta.items(), key=lambda kv: -abs(kv[1]))[:20]
        ),
        "overrides": rows,
    }


def only_runs(cmp: dict[str, Any], called: list[str], graphs: bool) -> dict:
    """The called overrides whose gain the profiles can't give, with why: they
    need a one-override run. With accelerator graphs on, the timed step
    replays its kernels with no host in the way: every override in the
    profiles is attributed. With graphs off, the host can bound the step: a
    host sync (``HOST_SYNC_MAX_PCT``) makes every override need one, else an
    override whose native kernels mostly didn't queue (``QUEUED_MIN_PCT``)."""
    rows = cmp["overrides"]
    out = {n: "not in the profiles" for n in called if n not in rows}
    if graphs:
        return out
    if cmp["host_sync_pct"] > HOST_SYNC_MAX_PCT:
        why = (
            f"host sync: {cmp['host_sync_pct']:.1f}% of the step blocked on the device"
        )
        return {n: why for n in called}
    for name in called:
        q = rows.get(name, {}).get("queued_pct")
        if q is not None and q < QUEUED_MIN_PCT:
            out[name] = f"host-bound: {q:.0f}% of its native device time queued"
    return out


#: The timing runs of each side whose profiled steps attribution reads, A/B/A
#: on one GPU: native, all, ..., all.rep2, native.rep2.
SIDES = {"native": ("native", "native.rep2"), "all": ("all", "all.rep2")}


def attribute_case(case_dir: Path, *, called: list[str], graphs: bool) -> dict:
    """The case's attribution from the profiled steps of its timing runs (those
    of ``SIDES`` that have a trace), written to ``<case_dir>/attribution.json``:
    ``compare``'s result, the runs read and how they pair (``same_gpu``, or
    ``cross_gpu`` when they ran on different GPUs), the accelerator-graphs
    mode (``graphs``) and ``only_runs``. ``only_runs`` reads the first pair
    (native, all) alone, which decides the one-override runs before the
    repeats exist."""
    found: dict[str, list[tuple[str, dict, dict]]] = {}
    for side, names in SIDES.items():
        found[side] = []
        for run in names:
            d = case_dir / run
            if (d / "trace.json.gz").exists():
                meta = json.loads((d / "e2e.json").read_text())
                found[side].append((run, meta, summarize(d / "trace.json.gz")))
    for side, runs in found.items():
        if not runs:
            meta_p = case_dir / SIDES[side][0] / "e2e.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            why = meta.get("profile_skipped") or meta.get("profile_error") or "no trace"
            raise ValueError(f"{case_dir}: no profiled step in the {side} runs ({why})")
    metas = [m for runs in found.values() for _, m, _ in runs]
    if len({m.get("graphs") for m in metas}) != 1:
        raise ValueError(f"{case_dir}: the profiled runs ran in different graphs modes")
    bound = set(found["all"][0][1]["kernels"])
    cmp = compare(
        [t for _, _, t in found["native"]], [t for _, _, t in found["all"]], bound
    )
    first = compare([found["native"][0][2]], [found["all"][0][2]], bound)
    uuids = {m.get("gpu_uuid") for m in metas}
    cmp["runs"] = {side: [r for r, _, _ in runs] for side, runs in found.items()}
    cmp["pairing"] = (
        "same_gpu" if len(uuids) == 1 and None not in uuids else "cross_gpu"
    )
    cmp["graphs"] = graphs
    cmp["only_runs"] = only_runs(first, called, graphs)
    (case_dir / "attribution.json").write_text(json.dumps(cmp, indent=1) + "\n")
    return cmp


def render(case: str, cmp: dict[str, Any]) -> str:
    nat, al = cmp["native"], cmp["all"]
    graphs = "graphs on" if cmp.get("graphs") else "graphs off"
    runs = " + ".join(cmp["runs"]["native"]) + " vs " + " + ".join(cmp["runs"]["all"])
    lines = [
        f"{case}: per step (ms), mean of the profiled steps of {runs}"
        f" ({cmp['steps']} each, {graphs}, {cmp['pairing']})",
        f"{'override':38s} {'calls':>5s} {'nat fwd':>8s} {'nat bwd':>8s} {'nat rc':>7s}"
        f" {'kernel':>8s} {'saved':>8s} {'noise':>6s} {'saved%':>7s} {'queued':>7s}",
    ]
    for name, r in sorted(cmp["overrides"].items(), key=lambda kv: -kv[1]["saved_ms"]):
        noise = "" if r["noise_ms"] is None else f"{r['noise_ms']:6.2f}"
        lines.append(
            f"{name:38s} {r['calls_fwd']:5.0f} {r['native_fwd_ms']:8.2f}"
            f" {r['native_bwd_ms']:8.2f} {r['native_rc_ms']:7.2f} {r['kernel_ms']:8.2f}"
            f" {r['saved_ms']:8.2f} {noise:>6s} {r['saved_pct']:6.1f}%"
            f" {r['queued_pct'] or 0:6.0f}%"
        )
    for label, s in (("native", nat), ("all", al)):
        lines.append(
            f"{label:6s}: device {s['device_ms']:.2f} (busy {s['device_busy_ms']:.2f}),"
            f" attributed {s['attributed_ms']:.2f}; host blocked on the device"
            f" {s['host_sync_ms']:.2f}; host {[round(x) for x in s['step_host_ms']]}"
        )
    lines.append("unattributed device time, all - native (largest changes):")
    for k, v in list(cmp["unattributed_delta_ms"].items())[:8]:
        lines.append(f"  {v:+8.2f}  {k[:100]}")
    for name, why in sorted(cmp.get("only_runs", {}).items()):
        lines.append(f"one-override run: {name} ({why})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir", type=Path, help="OUT/<case>, with its timing runs")
    case_dir = ap.parse_args().case_dir
    from run import called_kernels

    native = json.loads((case_dir / "native" / "e2e.json").read_text())
    kern = json.loads((case_dir / "all" / "e2e.json").read_text())
    cmp = attribute_case(
        case_dir, called=called_kernels(kern), graphs=bool(native.get("graphs"))
    )
    print(render(case_dir.name, cmp))


if __name__ == "__main__":
    sys.exit(main())
