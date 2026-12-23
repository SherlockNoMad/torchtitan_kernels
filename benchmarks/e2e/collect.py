# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Summarize run.py results (one or more OUT dirs) into the dashboard's e2e JSON.

    python benchmarks/e2e/collect.py e2e.json OUT [OUT ...]

Step time: the median over the timed steps after the first three (warm-up and
accelerator-graph capture), leaving out steps that shared the GPU with another
job. Memory: the peak over all steps. Bitwise: native and all-kernels give
the same loss, grad norm and parameter gradients (each one's hash), bit for
bit, at every step; from the default-mode timing runs when they reproduce
across their repeats (``default_mode_differs``), else from the deterministic
runs (``mode``, ``mode_reason``). Fallbacks: per override, the calls
of the all-kernels run whose bound kernel ran native's code (e2e_fallbacks),
of all its calls, with their distinct input signatures.

Comparisons stay on one GPU: the GPUs of a power-capped host run the same work
1-3% apart, by an amount that depends on the workload, so a comparison across
GPUs measures the GPUs. Per case, among the GPUs (by UUID) that ran both
``native`` and ``all`` (and their repeats ``native.rep2``, ``all.rep2``), the
one with the most runs (then the lowest noise floor) gives the baseline: native
is the mean of its native runs' step times there, all the mean of its all runs.
The noise floor is the larger relative spread of the two pairs ((max - min) /
mean); above ``DRIFT_PCT`` the case is flagged (``drift``). Each comparison
says how it paired (``pairing``): ``same_gpu``; ``cross_gpu`` when no native
ran on that GPU (a fallback to the case's baseline); ``unpaired`` for runs that
don't record their GPU (older data: as before, the fastest repeat across OUT
dirs).

Timing runs may profile steps after their timed ones (``profiled_steps``): no
timing figure reads them (``profiled_step_ms`` and ``profile_s`` record them
apart).

Attribution, a row per override (``source``): ``profile``, the device time its
kernels save per step (the mean over the profiled steps of the two native and
the two all runs) and its share of the native step time (run.py's
``attribution.json``, attribute.py), within its noise (``within_noise``) when
smaller than ``NOISE_MULT`` times ``attribution_noise_pct`` (the larger spread
of its device time between the two runs of a side); ``only-run``,
native step time minus the step time with that one override, over native,
against the native runs on the override run's GPU, for the overrides the
profiles can't attribute (``untrusted``: why) or any with a completed
one-override run. A one-override gain smaller than ``NOISE_MULT`` noise floors
is ``within_noise`` (rows paired on one GPU). With a profile, every row also
carries the profile's figures (``attributed_ms``, ``attributed_pct``; native's
and the kernel's device time by phase, ``native_fwd_ms`` ... ``kernel_rc_ms``,
and the kernel's total, ``kernel_ms``; the kernels behind them, ``kernels``:
per side and phase the longest kernels by full name with their device time
and launches per step, null for older attribution.json) and the share of the
override's native device time that queued behind other device work
(``queued_pct``: low where the host bounded its kernels). The case's ``profile`` gives how the device
time no override's tags cover changed, all minus native
(``unattributed_change_ms``; positive: the other kernels slowed, as under a
lower clock), and its largest changes by kernel (``unattributed_delta_ms``).
"""

import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# This checkout's torchtitan_kernels, not an installed one: e2e_kernels reads
# its interfaces' backends.
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
import e2e_kernels  # noqa: E402
from e2e_cases import BY_ID, PRIORITY_CASES  # noqa: E402
from e2e_host import WARMUP_STEPS as WARMUP  # noqa: E402
from e2e_kernels import _OPS  # noqa: E402

#: A noise floor (percent) above which a case is flagged: its repeats on one
#: GPU disagree, so the GPU's speed drifted, or one process ran slow.
DRIFT_PCT = 1.0
#: A gain within this many noise floors is within the case's noise.
NOISE_MULT = 2.0
#: The kernels with the largest unattributed change a case carries.
UNATTRIBUTED_TOP = 8


def _load(d: Path) -> dict | None:
    p = d / "e2e.json"
    return json.loads(p.read_text()) if p.exists() else None


def _timing(res: dict | None) -> dict:
    if res is None:
        return {"error": "not run"}
    steps = res.get("steps", [])
    # Steps with another job's process on the GPU are left out while 3 timed
    # steps remain; with fewer, the timing is marked shared_gpu.
    # A run that stopped before any timed step has no step time.
    after_warmup = (
        [] if res.get("error") and len(steps) <= WARMUP else (steps[WARMUP:] or steps)
    )
    clean = [s for s in after_warmup if not s.get("gpu_neighbors")]
    shared_gpu = len(clean) < min(3, len(after_warmup))
    timed = [s["ms"] for s in (after_warmup if shared_gpu else clean)]
    out = {
        "error": res.get("error"),
        "graphs": res.get("graphs"),
        "steps": len(steps),
        "step_ms": statistics.median(timed) if timed else None,
        "step_ms_min": min(timed) if timed else None,
        "step_ms_max": max(timed) if timed else None,
        "repeats": res.get("repeats", 1),
        "shared_steps": len(after_warmup) - len(clean),
        "shared_gpu": shared_gpu,
        "timed_steps": len(timed),
        "step_ms_all": [round(s["ms"], 2) for s in steps],
        "max_allocated_gib": max((s["max_allocated_gib"] for s in steps), default=None),
        "max_reserved_gib": max((s["max_reserved_gib"] for s in steps), default=None),
        "tokens_per_step": steps[-1]["tokens"] if steps else None,
        # the steps profiled after the timed ones (attribution), apart from
        # every timing figure, and the time they and the trace export added
        "profiled_step_ms": [round(s["ms"], 2) for s in res.get("profiled_steps", [])],
        "profile_s": res.get("profile_s"),
    }
    out["max_docs"] = res.get("max_docs")
    out["recipe_graphs"] = res.get("recipe_graphs")
    if res.get("graphs_fallback"):
        out["graphs_fallback"] = res["graphs_fallback"]
    # The GPU it ran on (None: older runs), and its state over the timed steps.
    out["gpu_uuid"] = res.get("gpu_uuid")
    out["gpu_index"] = res.get("gpu_index")
    out["wall_s"] = res.get("wall_s")
    out["gpu_wait_s"] = res.get("gpu_wait_s")
    timed_steps = after_warmup if shared_gpu else clean
    for key, field in (("sm_clock_mhz", "sm_clock_mhz"), ("power_w", "power_w")):
        vals = [v for s in timed_steps for v in (s.get(field) or []) if v is not None]
        out[key] = statistics.median(vals) if vals else None
    reasons = [s["throttle_reasons"] for s in timed_steps if s.get("throttle_reasons")]
    out["throttle_reasons"] = sorted(set().union(*reasons)) if reasons else None
    return out


def _fallbacks(res: dict | None) -> dict | None:
    """Per override whose bound kernel ran native's code in run ``res``: its
    calls (``calls``; None if the run recorded no step), how many of them ran
    native's forward (``native``: inputs the kernel doesn't take) or backward
    ops (``backward``), and their distinct input signatures. Calls are
    counted in the steps that run Python: with accelerator graphs, the
    warm-up and capture steps. None for a run from before the count, or not
    run."""
    if res is None or (
        "fallback_signatures" not in res
        and not any("fallbacks" in s for s in res.get("steps", []))
    ):
        return None
    calls: collections.Counter = collections.Counter()
    native: collections.Counter = collections.Counter()
    backward: collections.Counter = collections.Counter()
    for s in res.get("steps", []):
        calls.update(s.get("calls", {}))
        native.update(s.get("fallbacks", {}))
        backward.update(s.get("backward_fallbacks", {}))
    signatures = res.get("fallback_signatures") or {}
    out = {}
    for name in sorted(set(native) | set(backward) | set(signatures)):
        sigs = signatures.get(name, [])
        # A step that stopped (strict mode raises on the first fallback)
        # records no counts: its signatures still do.
        n = native[name] or sum(g["calls"] for g in sigs if g["kind"] == "native")
        b = backward[name] or sum(g["calls"] for g in sigs if g["kind"] == "backward")
        if n or b:
            out[name] = {
                "calls": calls[name] if res.get("steps") else None,
                "native": n,
                "backward": b,
                "signatures": sigs,
            }
    return out


def _error(run: dict) -> str:
    """A failed run's error, led by its root cause: with chained exceptions (a
    pipeline stage wraps its backward's error) the traceback's first exception
    line is the original one."""
    err = run.get("error") or ""
    for line in (run.get("traceback") or "").splitlines():
        if re.match(r"^[A-Za-z_][\w.]*(Error|Exception): ", line):
            root = line.strip()
            return err if root in err else f"{root} (raised as: {err.strip()})"
    return err


#: torchtitan's stop on a non-finite loss or grad norm ("... is not finite"), or NaN/Inf errors.
_NONFINITE = re.compile(r"not finite|non-finite|\bnan\b|\binf\b", re.IGNORECASE)


def _grads_compare(sa: list[dict], sb: list[dict], n: int) -> dict:
    """Compare the per-parameter gradient hashes of the first n steps: "grads"
    True or False, or None when a run has none (default mode, older runs)."""
    if not all(s.get("grad_hashes") is not None for s in sa[:n] + sb[:n]):
        return {"grads": None, "grads_available": False}
    out: dict = {"grads": True, "grads_available": True}
    for i in range(n):
        ha, hb = sa[i]["grad_hashes"], sb[i]["grad_hashes"]
        bad = [k for k in sorted(set(ha) | set(hb)) if ha.get(k) != hb.get(k)]
        if bad:
            out["grads"] = False
            out["grads_first_mismatch"] = {
                "step": sa[i]["step"],
                "count": len(bad),
                "of": len(set(ha) | set(hb)),
                "params": bad[:8],
            }
            break
    return out


def _bitwise(a: dict | None, b: dict | None, loss_recorded: bool = True) -> dict:
    """Compare two runs' loss, grad norm and parameter-gradient bits step by
    step. A pipeline stage other than the last records a sentinel loss (-1),
    not a loss: loss_recorded False leaves the loss out."""
    if a is None or b is None:
        return {"checked": False, "reason": "not run"}
    # the profiled steps too: untimed, but the same training
    sa = a["steps"] + a.get("profiled_steps", [])
    sb = b["steps"] + b.get("profiled_steps", [])
    if a.get("error") and b.get("error"):
        return {"checked": False, "reason": _error(a)}
    if a.get("error") or b.get("error"):
        # One run stopped where the other went on. A numerical stop (a
        # non-finite loss or grad norm) after identical steps is a divergence;
        # any other stop (out of memory, ...) says nothing about the numbers:
        # the steps both runs have are compared, else a plain mismatch below.
        failed, other, who = (b, a, "kernels") if b.get("error") else (a, b, "native")
        if len(other["steps"]) > len(failed["steps"]):
            n = len(failed["steps"])
            same = all(
                sa[i]["loss_hex"] == sb[i]["loss_hex"]
                and sa[i]["grad_norm_hex"] == sb[i]["grad_norm_hex"]
                for i in range(n)
            )
            if same and _NONFINITE.search(failed["error"]):
                return {
                    "checked": True,
                    "steps": n + 1,
                    "loss": False,
                    "grad_norm": False,
                    "loss_available": loss_recorded,
                    "grad_norm_available": True,
                    "diverged": {
                        "step": n + 1,
                        "run": who,
                        "error": _error(failed)[:300],
                    },
                }
        else:
            return {"checked": False, "reason": _error(failed)}
        stopped = {
            "run": who,
            "after_steps": len(failed["steps"]),
            "error": _error(failed)[:300],
        }
    else:
        stopped = None
    n = min(len(sa), len(sb))
    if n == 0:
        return {
            "checked": False,
            "reason": stopped["error"] if stopped else "no completed steps",
        }
    out = {"checked": True, "steps": n, "loss": True, "grad_norm": True}
    if stopped:
        out["stopped"] = (
            stopped  # one run ended early; the steps both have are compared
        )
    for i in range(n):
        for k in ("loss", "grad_norm"):
            if sa[i][f"{k}_hex"] != sb[i][f"{k}_hex"]:
                if out[k]:
                    out[f"{k}_first_mismatch"] = {
                        "step": sa[i]["step"],
                        "native": sa[i][k],
                        "kernels": sb[i][k],
                    }
                out[k] = False
    out["loss_available"] = loss_recorded and all(
        s["loss_hex"] is not None for s in sa[:n]
    )
    out["grad_norm_available"] = all(s["grad_norm_hex"] is not None for s in sa[:n])
    for k in ("loss", "grad_norm"):
        if not out[f"{k}_available"]:
            out[k] = None  # not comparable
    out.update(_grads_compare(sa, sb, n))
    ha, hb = a.get("last_grad_hashes"), b.get("last_grad_hashes")
    if not out["grads_available"] and ha is not None and hb is not None:
        # default-mode runs: the gradients their last step left
        bad = sorted(k for k in set(ha) | set(hb) if ha.get(k) != hb.get(k))
        out.update(grads=not bad, grads_available=True)
        if bad:
            out["grads_first_mismatch"] = {
                "step": a.get("last_grad_hashes_step"),
                "count": len(bad),
                "of": len(set(ha) | set(hb)),
                "params": bad[:8],
            }
    return out


#: A bitwise field's mismatch, in a reason.
_DIFFERS = {
    "loss": "loss differs",
    "grad_norm": "grad norm differs",
    "grads": "gradients differ",
}


def default_mode_differs(dirs: list[Path], last_stage: bool = True) -> str | None:
    """Why the default-mode timing runs can't give the bitwise verdict, or
    None when they can: ``native`` and ``native.rep2``, and ``all`` and
    ``all.rep2``, each give the same loss and grad norm at every step and the
    same gradients after the last one (``last_grad_hashes``), bit for bit.
    Then native eager reproduces in default mode, and native vs all compares
    the overrides alone; else the deterministic pair decides."""
    for x, y in (("native", "native.rep2"), ("all", "all.rep2")):
        b = _bitwise(*_pair(dirs, x, y), last_stage)
        if not b.get("checked"):
            return f"{x} vs {y}: {b.get('reason')}"
        if not b.get("grads_available"):
            return f"{x} vs {y}: no gradient hashes"
        bad = [
            ((b.get(f"{k}_first_mismatch") or {}).get("step") or 0, differs)
            for k, differs in _DIFFERS.items()
            if b.get(k) is False
        ]
        if bad:  # the first in training order
            step, differs = min(bad, key=lambda m: m[0])
            return f"{x} vs {y}: {differs} at step {step}"
    return None


def _det_unreliable(native_det: dict | None, native: dict | None) -> str | None:
    """Deterministic mode can switch native eager onto other kernels; when those
    misbehave, deterministic native no longer tracks default-mode native and its
    comparison says nothing about the overrides (e.g. a linear-attention backend
    that returns NaN at long sequences)."""
    if (
        not native_det
        or not native
        or not native_det.get("steps")
        or not native.get("steps")
    ):
        return None
    a, b = native_det["steps"][0].get("grad_norm"), native["steps"][0].get("grad_norm")
    if a is None or b is None or b == 0:
        return None
    if not (0.5 < a / b < 2):
        return (
            f"deterministic-mode native departs from default-mode native "
            f"(step-1 grad norm {a:.4g} vs {b:.4g})"
        )
    return None


def _verdict(
    det: dict,
    default: dict,
    unreliable: str | None = None,
    differs: str | None = "no default-mode check",
) -> dict:
    """Where the timing runs reproduce bit for bit (``differs`` None:
    ``default_mode_differs``), the default-mode pair decides. Else the
    deterministic-mode pair does; when it can't (a run failed), the timed
    default-mode pair can still show identical bits at every step; a
    default-mode mismatch then proves nothing, as native eager itself isn't
    reproducible there (atomics). ``mode`` says which decided, ``mode_reason``
    why."""
    if differs is None:
        return dict(
            default,
            mode="default",
            mode_reason="native and all each reproduced bit for bit in default mode",
            default_mode=default,
        )
    out = dict(det)
    out["mode"] = "deterministic"
    out["mode_reason"] = f"default mode doesn't reproduce: {differs}"
    out["default_mode"] = default
    ok = (
        lambda b: b.get("checked")
        and b.get("loss") is not False
        and b.get("grad_norm") is not False
        and b.get("grads") is not False
    )
    if unreliable:
        out["deterministic_unreliable"] = unreliable
    if (not det.get("checked") or unreliable) and ok(default):
        # The deterministic pair's own findings (a divergence, a mismatch) no
        # longer describe the verdict; its reason stays in deterministic_reason.
        for k in (
            "diverged",
            "stopped",
            "reason",
            "loss_first_mismatch",
            "grad_norm_first_mismatch",
            "grads_first_mismatch",
        ):
            out.pop(k, None)
        if default.get("stopped"):
            out["stopped"] = default["stopped"]
        out.update(
            {
                k: default[k]
                for k in (
                    "checked",
                    "steps",
                    "loss",
                    "grad_norm",
                    "loss_available",
                    "grad_norm_available",
                )
            }
        )
        out.update(
            {
                "grads": default.get("grads"),
                "grads_available": default.get("grads_available", False),
            }
        )
        out["mode"] = "default"
        out["deterministic_reason"] = unreliable or det.get("reason")
        out["mode_reason"] = (
            f"the deterministic runs couldn't decide ({out['deterministic_reason']})"
        )
    return out


def _fastest(dirs: list[Path], name: str) -> dict | None:
    """Of a timing run's repeats (one per root), the completed one with the
    lowest median step, unshared GPUs first; it records how many there were."""
    runs = [r for r in (_load(d / name) for d in dirs) if r is not None]
    if not runs:
        return None

    def key(r):
        t = _timing(r)
        return (
            r.get("error") is not None,
            bool(t.get("shared_gpu")),
            t.get("step_ms") or float("inf"),
        )

    return dict(min(runs, key=key), repeats=sum(r.get("error") is None for r in runs))


def _pair(dirs: list[Path], a: str, b: str) -> tuple[dict | None, dict | None]:
    """Two runs to compare bit for bit, from one root: the first root where both
    completed, else the one where they got furthest."""
    pairs = [(_load(d / a), _load(d / b)) for d in dirs]
    pairs = [p for p in pairs if p[0] is not None or p[1] is not None] or [(None, None)]
    done = lambda r: r is not None and r.get("error") is None
    for p in pairs:
        if done(p[0]) and done(p[1]):
            return p
    return max(pairs, key=lambda p: sum(len((r or {}).get("steps", [])) for r in p))


def _ok(r: dict | None) -> bool:
    return r is not None and r.get("error") is None and bool(_timing(r).get("step_ms"))


def _family(dirs: list[Path], run: str) -> list[dict]:
    """Timing run ``run`` and its repeats (``<run>.rep<k>``) in every root, in
    root order, each root's first run before its repeats."""
    pat = re.compile(re.escape(run) + r"(?:\.rep(\d+))?")
    out = []
    for d in dirs:
        found = []
        for p in d.iterdir() if d.is_dir() else []:
            m = pat.fullmatch(p.name)
            r = _load(p) if m else None
            if r is not None:
                found.append((int(m[1] or 1), r))
        out += [r for _, r in sorted(found, key=lambda x: x[0])]
    return out


def _by_gpu(runs: list[dict]) -> dict[str | None, list[dict]]:
    """Completed runs by GPU UUID (None: the run doesn't record it)."""
    out: dict[str | None, list[dict]] = {}
    for r in runs:
        if _ok(r):
            out.setdefault(r.get("gpu_uuid"), []).append(r)
    return out


def _spread_pct(runs: list[dict]) -> float | None:
    """Relative spread of runs' step times on one GPU, percent of their mean:
    None for a single run."""
    ms = [_timing(r)["step_ms"] for r in runs]
    if len(ms) < 2:
        return None
    return 100 * (max(ms) - min(ms)) / statistics.fmean(ms)


def _mean_timing(runs: list[dict]) -> dict:
    """A run measured several times on one GPU: the first one's timing (its
    steps, spread, memory), with the step time the mean of the runs' medians
    (``step_ms_runs``)."""
    ts = [_timing(r) for r in runs]
    out = dict(ts[0])
    ms = [t["step_ms"] for t in ts]
    out["step_ms"] = statistics.fmean(ms)
    out["step_ms_runs"] = ms
    out["repeats"] = len(ms)
    out["spread_pct"] = _spread_pct(runs)
    out["shared_gpu"] = any(t["shared_gpu"] for t in ts)
    return out


def _floor(*spreads: float | None) -> float | None:
    known = [x for x in spreads if x is not None]
    return max(known) if known else None


def _pick(groups: dict[str | None, list[dict]]) -> list[dict] | None:
    """The runs of the GPU with the most of them (known GPUs first)."""
    if not groups:
        return None
    return max(groups.items(), key=lambda kv: (kv[0] is not None, len(kv[1])))[1]


def _known(runs: list[dict] | None) -> bool:
    return bool(runs) and runs[0].get("gpu_uuid") is not None


def _baseline(dirs: list[Path]) -> dict:
    """The native and all-kernels runs to compare: ``native`` and ``all``
    (lists of runs on one GPU, or ``None`` with ``<side>_legacy``: one run,
    the fastest across roots, for runs that don't record their GPU or
    didn't complete) and how they pair."""
    nat, ker = _by_gpu(_family(dirs, "native")), _by_gpu(_family(dirs, "all"))
    both = [u for u in nat if u is not None and u in ker]
    if both:
        u = max(
            both,
            key=lambda u: (
                min(len(nat[u]), 2) + min(len(ker[u]), 2),
                -(_floor(_spread_pct(nat[u]), _spread_pct(ker[u])) or 0.0),
            ),
        )
        return {"pairing": "same_gpu", "native": nat[u], "all": ker[u]}
    n, k = _pick(nat), _pick(ker)
    out: dict = {"pairing": None}
    if n and k:
        out["pairing"] = "cross_gpu" if _known(n) and _known(k) else "unpaired"
    for side, runs in (("native", n), ("all", k)):
        if _known(runs):
            out[side] = runs
        else:
            # Older runs record no GPU: as before, the fastest repeat across
            # roots (or the failed run, for its error).
            out[side] = None
            out[side + "_legacy"] = _fastest(dirs, side)
    return out


def _wall_s(case_dirs: list[Path]) -> float | None:
    """The case's wall time: the sum of its runs' (set-aside attempts too) in
    the root where it took longest (a full pass, not a repeat pass)."""
    best = None
    for d in case_dirs:
        total = sum(
            r.get("wall_s") or 0.0
            for p in d.iterdir()
            if p.is_dir()
            for r in [_load(p)]
            if r is not None
        )
        best = max(best or 0.0, total) if total else best
    return round(best, 1) if best else None


def _profile(case_dirs: list[Path]) -> dict | None:
    """The case's attribution from its timing runs' profiles (run.py's
    ``attribution.json``), from the first root that has one."""
    for d in case_dirs:
        p = d / "attribution.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


def _within_noise(gain_pct: float, floor: float | None) -> bool | None:
    """|gain| < NOISE_MULT x the noise floor; None when the floor is unknown."""
    return None if floor is None else abs(gain_pct) < NOISE_MULT * floor


def _attribution_timing(
    case_dirs: list[Path],
    dname: str,
    base_uuid: str | None,
    base_ms: float | None,
    native_on: dict[str, float],
) -> tuple[dict, float | None, str | None]:
    """A one-override run's timing, the native step time it compares with,
    and how they pair: the native runs on the override run's GPU (the case's
    baseline GPU first); else the case's baseline (``cross_gpu``, or
    ``unpaired`` when a side doesn't record its GPU). Runs that don't record
    their GPU: as before, the fastest repeat across roots."""
    groups = _by_gpu(_family(case_dirs, dname))
    for u in [base_uuid] + [u for u in groups if u != base_uuid]:
        if u is not None and u in groups and u in native_on:
            return _mean_timing(groups[u]), native_on[u], "same_gpu"
    runs = _pick(groups)
    if _known(runs):
        t = _mean_timing(runs)
    else:
        t = _timing(_fastest(case_dirs, dname))
    if not (t.get("step_ms") and base_ms):
        return t, base_ms, None
    return t, base_ms, "cross_gpu" if _known(runs) and base_uuid else "unpaired"


def summarize(case_dirs: list[Path]) -> dict:
    """One case from its directories under one or more roots: timing runs
    compared on one GPU (module docstring), a bitwise pair from one root."""
    case = BY_ID[case_dirs[0].name]
    base = _baseline(case_dirs)
    native = base["native"][0] if base["native"] else base.get("native_legacy")
    kern = base["all"][0] if base["all"] else base.get("all_legacy")
    det_n, det_k = _pair(case_dirs, "native-det", "all-det")
    def_n, def_k = _pair(case_dirs, "native", "all")
    first = native or kern or {}
    calls: dict[str, int] | None = None  # unknown until the kernels run has a step
    for s in (kern or {}).get("steps", [])[:1]:
        calls = {n: c for n, c in s["calls"].items() if c}
    nt = _mean_timing(base["native"]) if base["native"] else _timing(native)
    kt = _mean_timing(base["all"]) if base["all"] else _timing(kern)
    n_spread, k_spread = nt.get("spread_pct"), kt.get("spread_pct")
    floor = _floor(n_spread, k_spread) if base["pairing"] == "same_gpu" else None
    # Native step time per GPU, for the one-override runs.
    native_on = {
        u: statistics.fmean(_timing(r)["step_ms"] for r in rs)
        for u, rs in _by_gpu(_family(case_dirs, "native")).items()
        if u is not None
    }
    out = {
        "case": case.id,
        "model": case.model,
        "layout": case.layout,
        "world": case.world,
        "fake_pp_rank": case.fake_pp_rank,
        "last_stage": case.last_stage,
        "note": case.note,
        "tier": case.tier,
        # Rank in PRIORITY_CASES (1: first), or None: the dashboard's priority
        # tab lists those cases by rank.
        "priority": (
            PRIORITY_CASES.index(case.id) + 1 if case.id in PRIORITY_CASES else None
        ),
        "trainer": first.get("trainer"),
        "model_config": first.get("model_config"),
        "parallelism": first.get("parallelism"),
        "training": first.get("training"),
        "recipe_local_compile_regions": first.get("recipe_local_compile_regions"),
        "torchtitan_commit": first.get("torchtitan_commit"),
        "torchtitan_kernels_commit": first.get("torchtitan_kernels_commit"),
        # torch.backends.cudnn.version() (None in older runs)
        "cudnn": first.get("cudnn"),
        "native": nt,
        "kernels": kt,
        # How native and all compare (module docstring), on which GPU, and
        # the case's noise floor from its repeats there.
        "pairing": base["pairing"],
        "gpu_uuid": nt.get("gpu_uuid") if base["pairing"] == "same_gpu" else None,
        "gpu_index": nt.get("gpu_index"),
        "native_spread_pct": n_spread,
        "kernels_spread_pct": k_spread,
        "noise_floor_pct": floor,
        "drift": None if floor is None else floor > DRIFT_PCT,
        "wall_s": _wall_s(case_dirs),
        "overrides_called": (
            None
            if calls is None
            else {n: c for n, c in calls.items() if n in e2e_kernels.BACKENDS}
        ),
        "declared_without_kernel_called": (
            None
            if calls is None
            else sorted(n for n in calls if n in e2e_kernels.NO_KERNEL)
        ),
        # Overrides whose bound kernel ran native's code in the "all" run.
        "fallbacks": _fallbacks(kern),
        # Kernels this case's "all" run leaves out: they crash on its inputs.
        "excluded_kernels": (kern or {}).get("excluded_kernels")
        or e2e_kernels.KNOWN_FAILURES.get(case.id, {}),
        "seq_len": first.get("seq_len"),
        "bitwise": _verdict(
            _bitwise(det_n, det_k, case.last_stage),
            _bitwise(def_n, def_k, case.last_stage),
            _det_unreliable(det_n, def_n),
            default_mode_differs(case_dirs, case.last_stage),
        ),
    }
    # With no override called, both runs execute the same code: their difference
    # is run-to-run noise, shown as such rather than as a gain.
    out["no_override_called"] = calls is not None and not out["overrides_called"]
    if nt.get("step_ms") and kt.get("step_ms"):
        out["speedup"] = nt["step_ms"] / kt["step_ms"]
        out["gain_pct"] = 100 * (nt["step_ms"] - kt["step_ms"]) / nt["step_ms"]
        out["gain_within_noise"] = _within_noise(out["gain_pct"], floor)
    attribution = []
    names = sorted(
        {d.name for cd in case_dirs for d in cd.glob("only_*") if "." not in d.name}
    )  # not a set-aside attempt ("<run>.shared<k>")
    for dname in names:
        name = dname.removeprefix("only_")
        if (
            name not in e2e_kernels.BACKENDS
        ):  # no kernel ran: there's no gain to attribute
            continue
        t, ref, pairing = _attribution_timing(
            case_dirs, dname, nt.get("gpu_uuid"), nt.get("step_ms"), native_on
        )
        row = {
            "name": name,
            "op": _OPS.get(name),
            "step_ms": t.get("step_ms"),
            "error": t.get("error"),
            "pairing": pairing,
            "gpu_index": t.get("gpu_index"),
        }
        if t.get("step_ms") and ref:
            row["native_step_ms"] = ref
            row["gain_ms"] = ref - t["step_ms"]
            row["gain_pct"] = 100 * row["gain_ms"] / ref
            # Against the noise of this GPU's runs: a gain across GPUs
            # includes the GPUs' difference.
            if pairing == "same_gpu":
                row["within_noise"] = _within_noise(row["gain_pct"], floor)
        attribution.append(row)
    # The timing runs' profiles: a row's gain where they give it and no
    # one-override run completed.
    prof = _profile(case_dirs)
    untagged = lambda side: side["device_ms"] - side["attributed_ms"]  # noqa: E731
    out["profile"] = prof and {
        "steps": prof["steps"],  # per run
        "runs": prof["runs"],
        "pairing": prof["pairing"],
        "graphs": prof["graphs"],
        "native_device_busy_ms": prof["native"]["device_busy_ms"],
        "host_sync_pct": prof["host_sync_pct"],
        "unattributed_change_ms": untagged(prof["all"]) - untagged(prof["native"]),
        "unattributed_delta_ms": dict(
            list(prof["unattributed_delta_ms"].items())[:UNATTRIBUTED_TOP]
        ),
    }
    pct = lambda ms: (  # noqa: E731
        None if ms is None or not nt.get("step_ms") else 100 * ms / nt["step_ms"]
    )
    untrusted = (prof or {}).get("only_runs", {})
    measured = {r["name"]: r for r in attribution}
    for name, p in (prof or {}).get("overrides", {}).items():
        if name not in e2e_kernels.BACKENDS:
            continue
        fields = {
            "attributed_ms": p["saved_ms"],
            # of the timed native step, as a one-override gain
            "attributed_pct": pct(p["saved_ms"]),
            "attribution_noise_ms": p["noise_ms"],
            "attribution_noise_pct": pct(p["noise_ms"]),
            "queued_pct": p["queued_pct"],
            **{f"native_{ph}_ms": p[f"native_{ph}_ms"] for ph in ("fwd", "bwd", "rc")},
            # (by phase: not in older attribution.json)
            **{
                f"kernel_{ph}_ms": p.get(f"kernel_{ph}_ms")
                for ph in ("fwd", "bwd", "rc")
            },
            "kernel_ms": p["kernel_ms"],
            # [{side, phase, name, ms, calls}] (not in older attribution.json)
            "kernels": p.get("kernels"),
        }
        r = measured.get(name)
        if name in untrusted or (r is not None and r.get("gain_ms") is not None):
            if r is None:  # its one-override run not made yet
                r = {
                    "name": name,
                    "op": _OPS.get(name),
                    "step_ms": None,
                    "error": "not run",
                }
                attribution.append(r)
            r.update(fields)
            continue
        if r is not None:
            attribution.remove(r)  # a failed one-override run gives way
        attribution.append(
            dict(
                name=name,
                op=_OPS.get(name),
                source="profile",
                gain_ms=fields["attributed_ms"],
                gain_pct=fields["attributed_pct"],
                within_noise=(
                    None
                    if fields["attributed_pct"] is None
                    else _within_noise(
                        fields["attributed_pct"], fields["attribution_noise_pct"]
                    )
                ),
                **fields,
            )
        )
    have = {r["name"] for r in attribution}
    for name in sorted(out["overrides_called"] or {}):
        if name not in have:
            attribution.append(
                {
                    "name": name,
                    "op": _OPS.get(name),
                    "step_ms": None,
                    "error": "not run",
                }
            )
    for r in attribution:
        r.setdefault("source", "only-run")
        if r["name"] in untrusted and r["source"] == "only-run":
            r["untrusted"] = untrusted[r["name"]]
    out["attribution"] = sorted(attribution, key=lambda r: -(r.get("gain_ms") or 0))
    return out


def main() -> None:
    dst = Path(sys.argv[1])
    dirs: dict[str, list[Path]] = {}
    for root in map(Path, sys.argv[2:]):
        for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name in BY_ID):
            dirs.setdefault(d.name, []).append(d)
    cases = {name: summarize(ds) for name, ds in dirs.items()}
    meta = next((c for c in cases.values() if c.get("torchtitan_commit")), {})
    env = {}
    for root in map(Path, sys.argv[2:]):
        for p in root.glob("*/native/e2e.json"):
            r = json.loads(p.read_text())
            env = {k: r.get(k) for k in ("gpu", "torch", "cudnn", "triton")}
            break
        if env:
            break
    data = {
        "schema": "e2e/1",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "description": "rank 0 of each config's full world on one GPU, fake process group; "
        "native eager vs every torchtitan_kernels kernel override",
        "torchtitan_commit": meta.get("torchtitan_commit"),
        "torchtitan_kernels_commit": meta.get("torchtitan_kernels_commit"),
        **env,
        "warmup_steps": WARMUP,
        "kernels": {n: _OPS[n] for n in e2e_kernels.BACKENDS},
        "kernel_backends": dict(e2e_kernels.BACKENDS),
        "no_kernel": list(e2e_kernels.NO_KERNEL),
        "cases": [cases[c.id] for c in BY_ID.values() if c.id in cases],
    }
    dst.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{len(data['cases'])} cases -> {dst}")


if __name__ == "__main__":
    main()
