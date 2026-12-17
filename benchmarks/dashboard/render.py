# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Render the perf dashboard: one self-contained HTML file, no network.

Reads dashboard data files (``bench.py --json``, ``collect_history.py``; the
format is in README.md), adds what the repo says about each op (status,
models and shapes, kernel README), and inlines it all into ``template.html``::

    python benchmarks/dashboard/render.py run.json [history.json ...] [-o dashboard.html]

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


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(meta.REPO_ROOT), *args], capture_output=True, text=True
    )
    return result.stdout.strip()


def _repo_name() -> str:
    url = _git("remote", "get-url", "origin")
    name = url.rstrip("/").removesuffix(".git").split("github.com")[-1].lstrip(":/")
    return name or "SherlockNoMad/torchtitan_kernels"


def build(datasets: list[dict], ops: dict | None = None) -> tuple[dict, list[str]]:
    """The page's data: the datasets merged, plus each op's status, models,
    shapes and the shapes each measured case covers. Also returns warnings."""
    ops = meta.interface_ops() if ops is None else ops
    warnings = []
    data = dict(sources={}, records=[], ratios=[], prs={}, excerpts=[], readmes={})
    status: dict[str, str] = {}
    for ds in datasets:
        if ds.get("schema") != SCHEMA:
            raise ValueError(f"unknown dashboard data schema {ds.get('schema')!r}")
        for src, info in ds.get("sources", {}).items():
            if src in data["sources"]:
                warnings.append(f"source {src} is in two inputs; keeping the first")
                continue
            data["sources"][src] = info
        for key in ("records", "ratios"):
            for rec in ds.get(key, []):
                if rec["op"] not in ops:
                    warnings.append(
                        f"{rec['src']}: no interface {rec['op']!r}; left out"
                    )
                    continue
                data[key].append(rec)
        data["prs"].update(ds.get("prs", {}))
        data["excerpts"] += ds.get("excerpts", [])
        for op, rd in ds.get("readmes", {}).items():
            data["readmes"].setdefault(op, rd)
        for op, st in ds.get("op_status", {}).items():
            if st == "merged" or op not in status:
                status[op] = st

    groups = meta.model_groups(ops)
    families: dict[str, set[str]] = {}
    for name, info in ops.items():
        info["status"] = "merged" if info["merged"] else status.get(name, "native")
        info["prs"] = sorted(
            int(n) for n, p in data["prs"].items() if p.get("op") == name
        )
        info["key_models"] = {}
        for key in info["model_dims"]:
            fm = meta.model_of_key(key)
            if fm is None:
                warnings.append(f"{name}: no model family for MODEL_DIMS key {key!r}")
                continue
            info["key_models"][key] = list(fm)
            families.setdefault(fm[0], set()).add(fm[1])
        if info["merged"]:
            perf = meta.kernel_readme(name)
            if perf:
                path = f"torchtitan_kernels/kernels/inductor_triton/{name}/README.md"
                data["readmes"][name] = dict(source="main", path=path, markdown=perf)

    coverage: dict[str, dict[str, dict]] = {}
    for rec in data["records"] + data["ratios"]:
        op_cov = coverage.setdefault(rec["op"], {})
        if rec["case"] not in op_cov or (
            rec.get("models") is not None and op_cov[rec["case"]]["level"] != "exact"
        ):
            op_cov[rec["case"]] = meta.case_coverage(
                rec["case"],
                ops[rec["op"]],
                groups.get(rec["op"], []),
                rec.get("models"),
            )
    unmatched = sorted(
        f"{op}: {case}"
        for op, cases in coverage.items()
        for case, cov in cases.items()
        if cov["level"] == "none" and not case.startswith("all ")
    )
    if unmatched:
        warnings.append(
            f"{len(unmatched)} cases name no model (left out under a model filter): "
            + "; ".join(unmatched[:5])
            + (" ..." if len(unmatched) > 5 else "")
        )

    descriptions = list(
        dict.fromkeys(ds["description"] for ds in datasets if ds.get("description"))
    )
    banners = list(dict.fromkeys(ds["banner"] for ds in datasets if ds.get("banner")))
    data.update(
        repo=next((ds["repo"] for ds in datasets if ds.get("repo")), None)
        or _repo_name(),
        commit=_git("rev-parse", "--short", "HEAD"),
        generated=datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        description=" · ".join(descriptions),
        banner=" ".join(banners),
        ops=ops,
        families={f: sorted(ms) for f, ms in sorted(families.items())},
        case_models=coverage,
    )
    return data, warnings


def render(data: dict) -> str:
    template = (HERE / "template.html").read_text()
    # Inlined in a <script> element: keep "</script>" and "<!--" out of it.
    payload = json.dumps(data, separators=(",", ":"))
    payload = payload.replace("</", "<\\/").replace("<!--", "<\\!--")
    return template.replace("/*__DATA__*/", payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "data",
        type=Path,
        nargs="*",
        help="dashboard data files (default: history.json next to this script)",
    )
    parser.add_argument("-o", "--output", type=Path, default=HERE / "dashboard.html")
    args = parser.parse_args()
    paths = args.data or [HERE / "history.json"]
    data, warnings = build([json.loads(p.read_text()) for p in paths])
    for w in warnings:
        print("warning:", w)
    html = render(data)
    args.output.write_text(html)
    print(
        f"{len(data['records'])} times, {len(data['ratios'])} ratios from "
        f"{len(data['sources'])} sources -> {args.output} ({len(html) / 1024:.0f} KiB)"
    )


if __name__ == "__main__":
    main()
