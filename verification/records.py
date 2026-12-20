# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ptxv records: what ``ptxv_verify.py --record`` found for each kernel backend
of an op, the kernel sources it found it on, and the ``Safety`` it supports.

One file per op, ``verification/records/<op>.json``:

    {"op": ..., "backends": {BACKEND: {
        "fingerprint": sha256 of the backend's kernel sources,
        "sources": [the files hashed],
        "toolchain": {"torch", "triton", "gpu", "ptxv"},
        "checks": [{"case", "pass", "tokens", "kernels": [...]}, ...],
        "uncovered": [kernels the shapes never reached, and why],
        "safety": {claim: bool}, "reasons": {claim: [why it's false]}}}}

``tests/test_safety.py`` reads them; nothing here needs a GPU or ptxv.
"""

import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "verification" / "records"
KERNELS = ROOT / "torchtitan_kernels" / "kernels"

CLAIMS = (
    "memory_safe",
    "race_free",
    "terminates",
    "initialized",
    "schedule_deterministic",
)

# The shapes a record checks, per pass of each model's case: every launch at
# BASE_TOKENS; at LOOP_TOKENS, the launches whose grid grew less than half as
# much as the tokens (each block loops over more rows); and each other kernel
# variant (name and block) at the first ladder count it runs at, when it fits
# THREAD_CAP simulated threads (ptxv keeps about 37 KB per thread).
BASE_TOKENS = (1, 129)
LOOP_TOKENS = 2049
THREAD_CAP = 1 << 20


# -- sources ----------------------------------------------------------------


def _module_file(module: str) -> Path | None:
    if not module.startswith("torchtitan_kernels.kernels"):
        return None
    path = ROOT.joinpath(*module.split("."))
    for p in (path.with_suffix(".py"), path / "__init__.py"):
        if p.is_file():
            return p
    return None


def _imports(path: Path) -> list[Path]:
    # the package a relative import starts from
    package = list(path.relative_to(ROOT).with_suffix("").parts)[:-1]
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = package[: len(package) - (node.level - 1)]
                base = ".".join(parent + ([base] if base else []))
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        for name in names:
            p = _module_file(name)
            if p is not None:
                found.append(p)
    return found


def kernel_sources(op: str, backend: str) -> list[Path]:
    """The files that make the backend's kernels: its package under
    ``torchtitan_kernels/kernels/<backend>/<op>`` (Python and manifest), and
    every module of ``torchtitan_kernels.kernels`` it imports, directly or not,
    that defines Triton kernels (``@triton.jit``). For ``inductor_triton``, also
    the runtime, which picks each kernel's launch config. The TritonOp runtime
    only wraps the kernels in autograd: a change there doesn't change the
    launches ptxv checks."""
    package = KERNELS / backend / op
    own = sorted(package.rglob("*.py")) + sorted(package.glob("manifest.json"))
    if backend == "inductor_triton":
        own.append(KERNELS / backend / "runtime.py")
    seen = set(own)
    queue = [p for p in own if p.suffix == ".py"]
    while queue:
        for p in _imports(queue.pop()):
            if p in seen or not _JIT.search(p.read_text()):
                continue
            seen.add(p)
            queue.append(p)
    return sorted(seen)


_JIT = re.compile(r"^\s*@triton\.jit", re.M)


def fingerprint(op: str, backend: str) -> tuple[str, list[str]]:
    """sha256 over the backend's kernel sources (path and bytes), and their
    paths."""
    h = hashlib.sha256()
    paths = []
    for p in kernel_sources(op, backend):
        rel = p.relative_to(ROOT).as_posix()
        paths.append(rel)
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest(), paths


# -- files ------------------------------------------------------------------


def path(op: str) -> Path:
    return RECORDS / f"{op}.json"


def load(op: str) -> dict:
    p = path(op)
    return json.loads(p.read_text()) if p.is_file() else {"op": op, "backends": {}}


def save(op: str, backend: str, entry: dict) -> None:
    record = load(op)
    record["backends"][backend] = entry
    record["backends"] = dict(sorted(record["backends"].items()))
    RECORDS.mkdir(parents=True, exist_ok=True)
    path(op).write_text(_dump(record) + "\n")


def _flat(x) -> bool:
    """Written on one line: a scalar, a list of scalars, or a dict of those
    that isn't all lists (a kernel's row is one line; ``reasons`` isn't)."""
    if isinstance(x, list):
        return all(not isinstance(v, (list, dict)) for v in x)
    if isinstance(x, dict):
        return all(_flat(v) and not isinstance(v, dict) for v in x.values()) and not (
            x and all(isinstance(v, list) for v in x.values())
        )
    return True


def _dump(x, depth: int = 0) -> str:
    """JSON with one line per kernel row, so a re-record's diff shows the
    checks that changed."""
    if _flat(x):
        return json.dumps(x)
    pad = " " * (depth + 1)
    if isinstance(x, dict):
        *head, last = x
        if (
            all(_flat(x[k]) for k in head)
            and isinstance(x[last], list)
            and not _flat(x[last])
        ):
            # a check: its fields on one line, then its kernels' rows
            fields = [f"{json.dumps(k)}: {json.dumps(x[k])}" for k in head]
            fields.append(f"{json.dumps(last)}: {_dump(x[last], depth)}")
            return "{" + ", ".join(fields) + "}"
        items = [f"{pad}{json.dumps(k)}: {_dump(v, depth + 1)}" for k, v in x.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * depth + "}"
    items = [pad + _dump(v, depth + 1) for v in x]
    return "[\n" + ",\n".join(items) + "\n" + " " * depth + "]"


def stale(op: str, backend: str) -> str | None:
    """Why the backend's record no longer stands, or None."""
    entry = load(op)["backends"].get(backend)
    if entry is None:
        return "no ptxv record"
    digest, paths = fingerprint(op, backend)
    if entry.get("fingerprint") != digest:
        moved = sorted(set(paths) ^ set(entry.get("sources", [])))
        what = "added or removed" if moved else "changed"
        files = ", ".join((moved or paths)[:3])
        return f"kernel sources {what} since the ptxv run ({files})"
    return None


# -- plan -------------------------------------------------------------------


def is_ours(name: str) -> bool:
    """A Triton kernel (this repo's, or Inductor's generated one), as opposed to
    a PyTorch or cuBLAS kernel the backend calls."""
    return bool(re.fullmatch(r"[A-Za-z_]\w*", name)) and not name.startswith(
        ("_Z", "cutlass", "cublas", "nvjet", "sm80_", "sm90_", "sm100_")
    )


def plan(ladder: list[dict], pass_: str) -> tuple[dict[int, list | None], list[dict]]:
    """``{tokens: None (every launch) | [(name, grid, block), ...]}`` to check
    for one pass of one case, and the kernel variants left unchecked."""
    rows = {r["tokens"]: r[pass_] for r in ladder if r.get(pass_) is not None}
    checks: dict[int, list | None] = {}
    covered = set()
    for t in BASE_TOKENS:
        if t in rows:
            checks[t] = None
            covered |= {(n, tuple(b)) for n, _, b in rows[t]}
    base = {}
    for n, g, b in rows.get(BASE_TOKENS[-1], []):
        base.setdefault((n, tuple(b)), _prod(g))
    if LOOP_TOKENS in rows:
        # launches whose blocks each take at least twice the rows: their grid
        # grew less than half as much as the tokens
        most = LOOP_TOKENS / BASE_TOKENS[-1] / 2
        looping = {
            (n, tuple(g), tuple(b))
            for n, g, b in rows[LOOP_TOKENS]
            if (n, tuple(b)) in base and _prod(g) <= most * base[(n, tuple(b))]
        }
        if looping:
            checks[LOOP_TOKENS] = sorted(looping)
    uncovered = []
    for t in sorted(rows):
        for n, g, b in rows[t]:
            v = (n, tuple(b))
            if v in covered:
                continue
            covered.add(v)
            threads = _prod(g) * _prod(b)
            if threads <= THREAD_CAP:
                if checks.get(t, ()) is not None:
                    checks[t] = sorted(
                        set(checks.get(t) or []) | {(n, tuple(g), tuple(b))}
                    )
            else:
                uncovered.append(
                    {
                        "pass": pass_,
                        "kernel": n,
                        "tokens": t,
                        "grid": g,
                        "block": b,
                        "why": f"first runs at {t} tokens with {threads} threads,"
                        f" over the {THREAD_CAP} ptxv can simulate here",
                    }
                )
    return dict(sorted(checks.items())), uncovered


def _prod(xs) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


# -- claims -----------------------------------------------------------------

_CLASS_CLAIM = {
    "fault": "memory_safe",
    "race": "race_free",
    "deadlock": "terminates",
    "nondeterministic": "schedule_deterministic",
}


def safety(checks: list[dict], uncovered: list[dict]) -> tuple[dict, dict]:
    """The claims the checks support, and why each false one is false.

    ``checks``: a record's checks. A kernel's verdict is ptxv's
    GB300 profile's when the strict one isn't clean. Our kernels must each be
    checked, completely, with the simulation matching the GPU; a PyTorch or
    cuBLAS kernel's findings count, but one ptxv can't check doesn't."""
    reasons: dict[str, list[str]] = {c: [] for c in CLAIMS}

    def fail(claims, why):
        for c in claims:
            if why not in reasons[c]:
                reasons[c].append(why)

    for r in checks:
        where = f"{r['pass']} at {r['case']}"
        if r.get("error"):
            if "no kernel launches recorded" not in r["error"]:
                fail(CLAIMS, f"{where}: not checked ({r['error'][:120]})")
            continue
        together = [k for k in r["kernels"] if k["name"].startswith("<")]
        for k in r["kernels"]:
            name = k["name"]
            ours = is_ours(name) or name.startswith("<")
            here = f"{name} ({where})"
            if k["classes"] == ["error"]:
                if together and not name.startswith("<"):
                    continue  # covered by the launches checked together
                if ours:
                    fail(
                        CLAIMS, f"{here}: ptxv can't check it: {k['findings'][0][:160]}"
                    )
                continue
            classes = (
                k["gb300_classes"] if k["gb300_classes"] is not None else k["classes"]
            )
            findings = (
                k.get("gb300_findings") if k["gb300_classes"] is not None else None
            )
            findings = findings if findings is not None else k["findings"]
            for cls, claim in _CLASS_CLAIM.items():
                if cls in classes:
                    fail([claim], f"{here}: {cls}")
            if "violation" in classes and any("S-INIT" in f for f in findings):
                fail(
                    ["initialized"],
                    f"{here}: " + next(f for f in findings if "S-INIT" in f)[:160],
                )
            if not ours:
                continue
            if not (k["certified"] or k["complete"]):
                fail(CLAIMS, f"{here}: not every schedule explored")
            if set(classes) & {"unmodeled", "inconclusive", "contract-unknown"}:
                fail(CLAIMS, f"{here}: {','.join(classes)}")
            if k["sim_equals_gpu"] is False and not (
                together and not name.startswith("<")
            ):
                fail(
                    CLAIMS,
                    f"{here}: ptxv's simulation doesn't reproduce the GPU's output",
                )
    for u in uncovered:
        if is_ours(u["kernel"]):
            fail(CLAIMS, f"{u['kernel']} ({u['pass']}): not checked: {u['why']}")
    claims = {c: not reasons[c] for c in CLAIMS}
    return claims, {c: v for c, v in reasons.items() if v}
