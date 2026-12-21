# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Summarize run.py results (one or more OUT dirs) into the dashboard's e2e JSON.

    python benchmarks/e2e/collect.py e2e.json OUT [OUT ...]

Step time: the median over the timed steps after the first three (warm-up and
accelerator-graph capture), leaving out steps that shared the GPU with another
job; with several OUT dirs holding the same run (repeat passes), the fastest
repeat. Memory: the peak over all steps. Bitwise: the
deterministic native and all-kernels runs give the same loss, grad norm and
parameter gradients (each one's hash), bit for bit, at every step.
Attribution: native step time minus the step time with that one override,
over native. Fallbacks: per override, the calls of the all-kernels run whose
bound kernel ran native's code (e2e_fallbacks), of all its calls, with their
distinct input signatures.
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
from e2e_cases import BY_ID  # noqa: E402
from e2e_host import WARMUP_STEPS as WARMUP  # noqa: E402
from e2e_kernels import _OPS  # noqa: E402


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
    }
    out["max_docs"] = res.get("max_docs")
    out["recipe_graphs"] = res.get("recipe_graphs")
    if res.get("graphs_fallback"):
        out["graphs_fallback"] = res["graphs_fallback"]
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
    return out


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


def _verdict(det: dict, default: dict, unreliable: str | None = None) -> dict:
    """The deterministic-mode pair decides. When it can't (a run failed), the
    timed default-mode pair can still show identical bits at every step; a
    default-mode mismatch proves nothing, as native eager itself isn't
    reproducible there (atomics)."""
    out = dict(det)
    out["mode"] = "deterministic"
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


def summarize(case_dirs: list[Path]) -> dict:
    """One case from its directories under one or more roots: a timing run is
    the fastest of its repeats, a bitwise pair comes from one root."""
    case = BY_ID[case_dirs[0].name]
    native, kern = _fastest(case_dirs, "native"), _fastest(case_dirs, "all")
    det_n, det_k = _pair(case_dirs, "native-det", "all-det")
    def_n, def_k = _pair(case_dirs, "native", "all")
    first = native or kern or {}
    calls: dict[str, int] | None = None  # unknown until the kernels run has a step
    for s in (kern or {}).get("steps", [])[:1]:
        calls = {n: c for n, c in s["calls"].items() if c}
    nt, kt = _timing(native), _timing(kern)
    out = {
        "case": case.id,
        "model": case.model,
        "layout": case.layout,
        "world": case.world,
        "fake_pp_rank": case.fake_pp_rank,
        "last_stage": case.last_stage,
        "note": case.note,
        "tier": case.tier,
        "trainer": first.get("trainer"),
        "model_config": first.get("model_config"),
        "parallelism": first.get("parallelism"),
        "training": first.get("training"),
        "recipe_local_compile_regions": first.get("recipe_local_compile_regions"),
        "torchtitan_commit": first.get("torchtitan_commit"),
        "torchtitan_kernels_commit": first.get("torchtitan_kernels_commit"),
        "native": nt,
        "kernels": kt,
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
        ),
    }
    # With no override called, both runs execute the same code: their difference
    # is run-to-run noise, shown as such rather than as a gain.
    out["no_override_called"] = calls is not None and not out["overrides_called"]
    if nt.get("step_ms") and kt.get("step_ms"):
        out["speedup"] = nt["step_ms"] / kt["step_ms"]
        out["gain_pct"] = 100 * (nt["step_ms"] - kt["step_ms"]) / nt["step_ms"]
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
        t = _timing(_fastest(case_dirs, dname))
        row = {
            "name": name,
            "op": _OPS.get(name),
            "step_ms": t.get("step_ms"),
            "error": t.get("error"),
        }
        if t.get("step_ms") and nt.get("step_ms"):
            row["gain_ms"] = nt["step_ms"] - t["step_ms"]
            row["gain_pct"] = 100 * row["gain_ms"] / nt["step_ms"]
        attribution.append(row)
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
        "kernels": {n: _OPS[n] for n in e2e_kernels.BACKENDS},
        "kernel_backends": dict(e2e_kernels.BACKENDS),
        "no_kernel": list(e2e_kernels.NO_KERNEL),
        "cases": [cases[c.id] for c in BY_ID.values() if c.id in cases],
    }
    dst.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{len(data['cases'])} cases -> {dst}")


if __name__ == "__main__":
    main()
