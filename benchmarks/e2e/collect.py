# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Summarize run.py results (one or more OUT dirs) into the dashboard's e2e JSON.

    python benchmarks/e2e/collect.py e2e.json OUT [OUT ...]

Step time: the median over the timed steps after the first three (warm-up and
accelerator-graph capture). Memory: the peak over all steps. Bitwise: the
deterministic native and all-kernels runs give the same loss and grad norm,
bit for bit, at every step. Attribution: native step time minus the step time
with that one override, over native.
"""

import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2e_cases import BY_ID  # noqa: E402
from e2e_kernels import _OPS, NO_KERNEL  # noqa: E402

WARMUP = 3


def _load(d: Path) -> dict | None:
    p = d / "e2e.json"
    return json.loads(p.read_text()) if p.exists() else None


def _timing(res: dict | None) -> dict:
    if res is None:
        return {"error": "not run"}
    steps = res.get("steps", [])
    # Steps with another job's process on the GPU are left out while 3 timed
    # steps remain; with fewer, the timing is marked shared_gpu.
    after_warmup = steps[WARMUP:] or steps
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
        "shared_steps": len(after_warmup) - len(clean),
        "shared_gpu": shared_gpu,
        "timed_steps": len(timed),
        "step_ms_all": [round(s["ms"], 2) for s in steps],
        "max_allocated_gib": max((s["max_allocated_gib"] for s in steps), default=None),
        "max_reserved_gib": max((s["max_reserved_gib"] for s in steps), default=None),
        "tokens_per_step": steps[-1]["tokens"] if steps else None,
    }
    out["max_docs"] = res.get("max_docs")
    out["recipe_graphs"] = res.get("recipe_graphs")
    if res.get("graphs_fallback"):
        out["graphs_fallback"] = res["graphs_fallback"]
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


def _bitwise(a: dict | None, b: dict | None, loss_recorded: bool = True) -> dict:
    """Compare two runs' loss and grad norm bits step by step. A pipeline stage
    other than the last records a sentinel loss (-1), not a loss: loss_recorded
    False leaves the loss out."""
    if a is None or b is None:
        return {"checked": False, "reason": "not run"}
    sa, sb = a["steps"], b["steps"]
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
            same = all(sa[i]["loss_hex"] == sb[i]["loss_hex"] and sa[i]["grad_norm_hex"] == sb[i]["grad_norm_hex"]
                       for i in range(n))
            if same and _NONFINITE.search(failed["error"]):
                return {"checked": True, "steps": n + 1, "loss": False, "grad_norm": False,
                        "loss_available": loss_recorded, "grad_norm_available": True,
                        "diverged": {"step": n + 1, "run": who, "error": _error(failed)[:300]}}
        else:
            return {"checked": False, "reason": _error(failed)}
        stopped = {"run": who, "after_steps": len(failed["steps"]), "error": _error(failed)[:300]}
    else:
        stopped = None
    n = min(len(sa), len(sb))
    if n == 0:
        return {"checked": False, "reason": stopped["error"] if stopped else "no completed steps"}
    out = {"checked": True, "steps": n, "loss": True, "grad_norm": True}
    if stopped:
        out["stopped"] = stopped  # one run ended early; the steps both have are compared
    for i in range(n):
        for k in ("loss", "grad_norm"):
            if sa[i][f"{k}_hex"] != sb[i][f"{k}_hex"]:
                if out[k]:
                    out[f"{k}_first_mismatch"] = {
                        "step": sa[i]["step"], "native": sa[i][k], "kernels": sb[i][k]}
                out[k] = False
    out["loss_available"] = loss_recorded and all(s["loss_hex"] is not None for s in sa[:n])
    out["grad_norm_available"] = all(s["grad_norm_hex"] is not None for s in sa[:n])
    for k in ("loss", "grad_norm"):
        if not out[f"{k}_available"]:
            out[k] = None  # not comparable
    return out


def _det_unreliable(native_det: dict | None, native: dict | None) -> str | None:
    """Deterministic mode can switch native eager onto other kernels; when those
    misbehave, deterministic native no longer tracks default-mode native and its
    comparison says nothing about the overrides (e.g. a linear-attention backend
    that returns NaN at long sequences)."""
    if not native_det or not native or not native_det.get("steps") or not native.get("steps"):
        return None
    a, b = native_det["steps"][0].get("grad_norm"), native["steps"][0].get("grad_norm")
    if a is None or b is None or b == 0:
        return None
    if not (0.5 < a / b < 2):
        return (f"deterministic-mode native departs from default-mode native "
                f"(step-1 grad norm {a:.4g} vs {b:.4g})")
    return None


def _verdict(det: dict, default: dict, unreliable: str | None = None) -> dict:
    """The deterministic-mode pair decides. When it can't (a run failed), the
    timed default-mode pair can still show identical bits at every step; a
    default-mode mismatch proves nothing, as native eager itself isn't
    reproducible there (atomics)."""
    out = dict(det)
    out["mode"] = "deterministic"
    out["default_mode"] = default
    ok = lambda b: b.get("checked") and b.get("loss") is not False and b.get("grad_norm") is not False
    if unreliable:
        out["deterministic_unreliable"] = unreliable
    if (not det.get("checked") or unreliable) and ok(default):
        # The deterministic pair's own findings (a divergence, a mismatch) no
        # longer describe the verdict; its reason stays in deterministic_reason.
        for k in ("diverged", "stopped", "reason", "loss_first_mismatch", "grad_norm_first_mismatch"):
            out.pop(k, None)
        if default.get("stopped"):
            out["stopped"] = default["stopped"]
        out.update({k: default[k] for k in ("checked", "steps", "loss", "grad_norm", "loss_available", "grad_norm_available")})
        out["mode"] = "default"
        out["deterministic_reason"] = unreliable or det.get("reason")
    return out


def summarize(case_dir: Path) -> dict:
    case = BY_ID[case_dir.name]
    native, kern = _load(case_dir / "native"), _load(case_dir / "all")
    first = native or kern or {}
    calls: dict[str, int] | None = None  # unknown until the kernels run has a step
    for s in (kern or {}).get("steps", [])[:1]:
        calls = {n: c for n, c in s["calls"].items() if c}
    nt, kt = _timing(native), _timing(kern)
    out = {
        "case": case.id, "model": case.model, "layout": case.layout, "world": case.world,
        "fake_pp_rank": case.fake_pp_rank, "last_stage": case.last_stage,
        "note": case.note, "tier": case.tier,
        "trainer": first.get("trainer"), "model_config": first.get("model_config"),
        "parallelism": first.get("parallelism"), "training": first.get("training"),
        "recipe_local_compile_regions": first.get("recipe_local_compile_regions"),
        "torchtitan_commit": first.get("torchtitan_commit"),
        "torchtitan_kernels_commit": first.get("torchtitan_kernels_commit"),
        "native": nt, "kernels": kt,
        "overrides_called": None if calls is None else {n: c for n, c in calls.items() if n in _OPS},
        "declared_without_kernel_called": None if calls is None else sorted(n for n in calls if n in NO_KERNEL),
        "seq_len": first.get("seq_len"),
        "bitwise": _verdict(
            _bitwise(_load(case_dir / "native-det"), _load(case_dir / "all-det"), case.last_stage),
            _bitwise(native, kern, case.last_stage),
            _det_unreliable(_load(case_dir / "native-det"), native),
        ),
    }
    # With no override called, both runs execute the same code: their difference
    # is run-to-run noise, shown as such rather than as a gain.
    out["no_override_called"] = calls is not None and not out["overrides_called"]
    if nt.get("step_ms") and kt.get("step_ms"):
        out["speedup"] = nt["step_ms"] / kt["step_ms"]
        out["gain_pct"] = 100 * (nt["step_ms"] - kt["step_ms"]) / nt["step_ms"]
    attribution = []
    for d in sorted(case_dir.glob("only_*")):
        if "." in d.name:  # a set-aside attempt (run.py: "<run>.shared<k>")
            continue
        name = d.name.removeprefix("only_")
        t = _timing(_load(d))
        row = {"name": name, "op": _OPS.get(name), "step_ms": t.get("step_ms"), "error": t.get("error")}
        if t.get("step_ms") and nt.get("step_ms"):
            row["gain_ms"] = nt["step_ms"] - t["step_ms"]
            row["gain_pct"] = 100 * row["gain_ms"] / nt["step_ms"]
        attribution.append(row)
    have = {r["name"] for r in attribution}
    for name in sorted(out["overrides_called"] or {}):
        if name not in have:
            attribution.append({"name": name, "op": _OPS.get(name), "step_ms": None, "error": "not run"})
    out["attribution"] = sorted(attribution, key=lambda r: -(r.get("gain_ms") or 0))
    return out


def main() -> None:
    dst = Path(sys.argv[1])
    cases = {}
    for root in map(Path, sys.argv[2:]):
        for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name in BY_ID):
            s = summarize(d)
            prev = cases.get(d.name)
            # several roots: keep the one with more completed runs
            if prev is None or (s["kernels"].get("step_ms") and not prev["kernels"].get("step_ms")):
                cases[d.name] = s
    meta = next((c for c in cases.values() if c.get("torchtitan_commit")), {})
    env = {}
    for root in map(Path, sys.argv[2:]):
        for p in root.glob("*/native/e2e.json"):
            r = json.loads(p.read_text())
            env = {k: r.get(k) for k in ("gpu", "torch", "triton")}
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
        "kernels": dict(_OPS), "no_kernel": list(NO_KERNEL),
        "cases": [cases[c.id] for c in BY_ID.values() if c.id in cases],
    }
    dst.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{len(data['cases'])} cases -> {dst}")


if __name__ == "__main__":
    main()
