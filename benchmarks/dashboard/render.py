# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Render the perf dashboard: one self-contained HTML file, no network.

Reads ``bench.py`` runs (the format is in README.md), from ``--json`` files
or from the stores ``--upload`` wrote to, adds what the repo says about each op
(summary, region, models and their shapes), and inlines it all into
``template.html``::

    python benchmarks/dashboard/render.py run.json [older_run.json ...] [-o dashboard.html]
    python benchmarks/dashboard/render.py s3://bucket/prefix  # every run in the store
    python benchmarks/dashboard/render.py  # the store in $TORCHTITAN_KERNELS_BENCH_STORE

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
import store  # noqa: E402

SCHEMA = 1


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(meta.REPO_ROOT), *args], capture_output=True, text=True
    )
    return result.stdout.strip()


def _repo_name() -> str:
    url = _git("remote", "get-url", "origin")
    name = url.rstrip("/").removesuffix(".git").split("github.com")[-1].lstrip(":/")
    return name or "SherlockNoMad/torchtitan_kernels"


def newest(records: list[dict], sources: dict) -> list[dict]:
    """Each number's newest result: for every op, case, token count and
    backend, the records of the newest run that measured it, per pass (a time,
    or an error such as out of memory). Runs may be partial: one op, one token
    count, one backend. The page applies the same rule."""

    def when(src: str) -> tuple[str, str]:
        info = sources.get(src, {})
        return (info.get("started") or info.get("date") or "", src)

    groups: dict[tuple, dict[str, list[dict]]] = {}
    for rec in records:
        key = (rec["op"], rec["case"], rec["tokens"], rec["series"])
        groups.setdefault(key, {}).setdefault(rec["src"], []).append(rec)
    kept = {}
    for by_src in groups.values():
        order = sorted(by_src, key=when, reverse=True)
        for pss in ("fwd", "bwd"):
            for src in order:
                recs = by_src[src]
                if any(
                    r.get("error") or (r["pass"] == pss and r["metric"] == "gpu_us")
                    for r in recs
                ):
                    kept.update(
                        (id(r), r) for r in recs if r["pass"] == pss or r.get("error")
                    )
                    break
    return list(kept.values())


def build(runs: list[dict], ops: dict | None = None) -> tuple[dict, list[str]]:
    """The page's data: each number's newest result across the runs (see
    ``newest``) and the runs they come from, each op's interface metadata and
    model families, and the ``MODEL_DIMS`` keys each measured case covers. Also
    returns warnings."""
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
            records.append(rec)
    records = newest(records, sources)
    merged = len(sources)
    used = {rec["src"] for rec in records}
    sources = {src: info for src, info in sources.items() if src in used}

    families: dict[str, set[str]] = {}
    for name, info in ops.items():
        info["key_models"] = {}
        for key in info["model_dims"]:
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
        description=_describe(runs, merged),
        ops=ops,
        families={f: sorted(ms) for f, ms in sorted(families.items())},
        case_models=coverage,
        sources=sources,
        records=records,
    )
    return data, warnings


def _describe(runs: list[dict], merged: int) -> str:
    if len(runs) == 1:
        return runs[0].get("description", "")
    days = sorted(info.get("date", "") for r in runs for info in r["sources"].values())
    return (
        f"{merged} runs merged, {days[0]} to {days[-1]}: each number is its "
        "newest result"
    )


def render(data: dict) -> str:
    template = (HERE / "template.html").read_text()
    # Inlined in a <script> element: "\u003c" keeps "</script>" and "<!--" out
    # of it and is still JSON.
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*__DATA__*/", payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "runs",
        nargs="*",
        help="bench.py --json files, or s3://bucket[/prefix] stores "
        f"(default: ${store.ENV})",
    )
    parser.add_argument("-o", "--output", type=Path, default=HERE / "dashboard.html")
    args = parser.parse_args()
    if not args.runs:
        try:
            args.runs = [store.resolve(None)]
        except ValueError as e:
            parser.error(str(e))
    runs = []
    for spec in args.runs:
        if spec.startswith("s3://"):
            got = store.runs(spec)
            print(f"{len(got)} runs in {spec}")
            runs += got
        else:
            runs.append(json.loads(Path(spec).read_text()))
    data, warnings = build(runs)
    for w in warnings:
        print("warning:", w)
    html = render(data)
    args.output.write_text(html)
    print(
        f"{len(data['records'])} numbers from {len(data['sources'])} runs -> "
        f"{args.output} ({len(html) / 1024:.0f} KiB)"
    )


if __name__ == "__main__":
    main()
