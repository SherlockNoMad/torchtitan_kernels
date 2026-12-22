# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Render the perf dashboard: one self-contained HTML file, no network.

Reads ``bench.py --json`` runs (the format is in README.md), adds what the
repo says about each op (summary, region, models and their shapes), and
inlines it all into ``template.html``::

    python benchmarks/dashboard/render.py run.json [older_run.json ...] [-o dashboard.html]
        [--e2e e2e.json]

``--e2e`` adds the end-to-end page from ``benchmarks/e2e/collect.py``'s JSON.
Open the output in a browser; it needs no server.
"""

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import meta  # noqa: E402

SCHEMA = 1
E2E_SCHEMA = "e2e/1"
# Fields of an e2e case the page doesn't show and a public page shouldn't
# carry (the machine and the GPU the case ran on), at any depth of the case.
_E2E_DROP = ("host", "gpu_uuid", "gpu_index")


def is_debug_model(key: str) -> bool:
    """A ``MODEL_DIMS`` key of a debug model (torchtitan's debugmodel flavors,
    flux-debug, the debug vision towers): not a perf target, so the page
    leaves its shapes, cases and model out (bench.py doesn't measure them)."""
    return "debug" in key.lower()


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(meta.REPO_ROOT), *args], capture_output=True, text=True
    )
    return result.stdout.strip()


def _repo_name() -> str:
    url = _git("remote", "get-url", "origin")
    name = url.rstrip("/").removesuffix(".git").split("github.com")[-1].lstrip(":/")
    return name or "SherlockNoMad/torchtitan_kernels"


def _drop(x):
    if isinstance(x, dict):
        return {k: _drop(v) for k, v in x.items() if k not in _E2E_DROP}
    if isinstance(x, list):
        return [_drop(v) for v in x]
    return x


def e2e_data(e2e: dict) -> dict:
    """collect.py's e2e JSON as the page carries it: the same, less the fields
    in ``_E2E_DROP``."""
    if e2e.get("schema") != E2E_SCHEMA:
        raise ValueError(f"unknown e2e data schema {e2e.get('schema')!r}")
    return dict(e2e, cases=[_drop(c) for c in e2e["cases"]])


def build(
    runs: list[dict], ops: dict | None = None, e2e: dict | None = None
) -> tuple[dict, list[str]]:
    """The page's data: the runs' sources and records, each op's interface
    metadata and model families, and the ``MODEL_DIMS`` keys each measured
    case covers; with ``e2e`` (collect.py's JSON) the end-to-end page's.
    Also returns warnings."""
    ops = meta.interface_ops() if ops is None else ops
    warnings = []
    sources, records = {}, []
    for run in runs:
        if run.get("schema") != SCHEMA:
            raise ValueError(f"unknown dashboard data schema {run.get('schema')!r}")
        for src, info in run["sources"].items():
            if src in sources:
                warnings.append(f"source {src} is in two inputs; keeping the first")
                continue
            sources[src] = info
        for rec in run["records"]:
            if rec["op"] not in ops:
                warnings.append(f"{rec['src']}: no interface {rec['op']!r}; left out")
                continue
            models = rec.get("models") or []
            if models and all(is_debug_model(m) for m in models):
                continue  # a debug model's case (older runs measured them)
            records.append(rec)

    families: dict[str, set[str]] = {}
    for name, info in ops.items():
        info["key_models"] = {}
        if info.get("model_dims"):
            info["model_dims"] = {
                k: v for k, v in info["model_dims"].items() if not is_debug_model(k)
            }
        for key in info["model_dims"] or {}:
            fm = meta.model_of_key(key)
            if fm is None:
                warnings.append(f"{name}: no model family for MODEL_DIMS key {key!r}")
                continue
            info["key_models"][key] = list(fm)
            families.setdefault(fm[0], set()).add(fm[1])

    # The shapes each case covers: the run lists the case's models.
    coverage: dict[str, dict[str, list[str]]] = {}
    for rec in records:
        keys = set(rec.get("models") or []) & set(ops[rec["op"]]["model_dims"])
        cases = coverage.setdefault(rec["op"], {})
        cases[rec["case"]] = sorted(set(cases.get(rec["case"], [])) | keys)
    uncovered = sorted(
        f"{op}: {c}" for op, cs in coverage.items() for c, k in cs.items() if not k
    )
    if uncovered:
        warnings.append(
            f"{len(uncovered)} cases list no MODEL_DIMS key (left out under a model "
            f"filter): "
            + "; ".join(uncovered[:5])
            + (" ..." if len(uncovered) > 5 else "")
        )

    data = dict(
        repo=_repo_name(),
        commit=_git("rev-parse", "--short", "HEAD"),
        generated=datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        description=" · ".join(
            dict.fromkeys(r["description"] for r in runs if r.get("description"))
        ),
        ops=ops,
        families={f: sorted(ms) for f, ms in sorted(families.items())},
        case_models=coverage,
        sources=sources,
        records=records,
    )
    if e2e is not None:
        data["e2e"] = e2e_data(e2e)
        unknown = sorted(
            {op for op in e2e.get("kernels", {}).values() if op not in ops}
        )
        if unknown:
            warnings.append(f"e2e: no interface for kernel ops {', '.join(unknown)}")
    return data, warnings


def render(data: dict) -> str:
    template = (HERE / "template.html").read_text()
    # Inlined in a <script> element: "\u003c" keeps "</script>" and "<!--" out
    # of it and is still JSON.
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*__DATA__*/", payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path, nargs="+", help="bench.py --json outputs")
    parser.add_argument("-o", "--output", type=Path, default=HERE / "dashboard.html")
    parser.add_argument(
        "--e2e", type=Path, help="benchmarks/e2e/collect.py output: the end-to-end page"
    )
    args = parser.parse_args()
    e2e = json.loads(args.e2e.read_text()) if args.e2e else None
    data, warnings = build([json.loads(p.read_text()) for p in args.runs], e2e=e2e)
    for w in warnings:
        print("warning:", w)
    html = render(data)
    args.output.write_text(html)
    e2e_note = f", {len(data['e2e']['cases'])} e2e cases" if "e2e" in data else ""
    print(
        f"{len(data['records'])} numbers from {len(data['sources'])} runs{e2e_note} -> "
        f"{args.output} ({len(html) / 1024:.0f} KiB)"
    )


if __name__ == "__main__":
    main()
