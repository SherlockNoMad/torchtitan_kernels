# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Collect the perf numbers in PR descriptions into a dashboard data file.

Every number is read from the markdown table it was posted in; none is
retyped. Tables ``bench.py`` printed are read by their headers;
``history_specs.py`` says how to read the others. Writes ``history.json``
(see ``README.md`` for the format) for ``render.py``::

    python benchmarks/dashboard/collect_history.py [--refresh] [-o history.json]

Needs ``gh`` (logged in) and ``git``. PR descriptions are cached under
``--cache``; a rerun fetches only PRs updated since, or all with
``--refresh``.
"""

import argparse
import datetime
import json
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from history_specs import COMPILE, KERNEL, NATIVE, PR_OPS, SPECS  # noqa: E402
from meta import interface_ops, perf_section, REPO_ROOT  # noqa: E402

_PR_FIELDS = (
    "number,title,state,body,headRefName,headRefOid,baseRefName,"
    "mergedAt,createdAt,updatedAt,url,files"
)
_TOKENS = {"k": 1024, "m": 1024 * 1024}
_PERF_HEADING = re.compile(r"result|perf|bench|speed|timing|measur", re.I)
_BANNER = (
    "Historical, not re-measured: each number was posted with its PR, on that "
    "PR's commit and torch build, and links back to it. Times from different "
    "PRs aren't one run; a speedup always divides two times from the same table."
)


# -- fetching ---------------------------------------------------------------


def _gh(*args: str) -> str:
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    ).stdout


def fetch_prs(repo: str, cache: Path, refresh: bool) -> dict[int, dict]:
    cache.mkdir(parents=True, exist_ok=True)
    index = json.loads(
        _gh(
            "pr",
            "list",
            "--repo",
            repo,
            "--state",
            "all",
            "--limit",
            "1000",
            "--json",
            "number,updatedAt",
        )
    )
    prs = {}
    for entry in index:
        path = cache / f"pr_{entry['number']}.json"
        pr = json.loads(path.read_text()) if path.exists() else None
        if refresh or pr is None or pr.get("updatedAt") != entry["updatedAt"]:
            pr = json.loads(
                _gh(
                    "pr",
                    "view",
                    str(entry["number"]),
                    "--repo",
                    repo,
                    "--json",
                    _PR_FIELDS,
                )
            )
            path.write_text(json.dumps(pr))
        prs[pr["number"]] = pr
    return prs


def _git_show(ref: str, path: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{ref}:{path}"],
        capture_output=True,
        text=True,
    )
    return result.stdout if result.returncode == 0 else None


# -- markdown ---------------------------------------------------------------


def _cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)]


def sections(body: str) -> list[tuple[str, str]]:
    """``(heading, text)`` per ``##``-``####`` section; the text before the
    first heading has heading ``""``."""
    parts = re.split(r"(?m)^(#{1,4} .*)$", body.replace("\r\n", "\n"))
    out = [("", parts[0])]
    for i in range(1, len(parts), 2):
        out.append((parts[i].lstrip("#").strip(), parts[i + 1]))
    return out


def tables(body: str) -> list[dict]:
    """Every markdown table in ``body``, in order, with its section heading
    and the paragraph before it."""
    lines = body.replace("\r\n", "\n").split("\n")
    out, para, heading, i = [], [], "", 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"^#{1,6} ", line):
            heading, para = line.lstrip("#").strip(), []
        elif (
            line.lstrip().startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1])
        ):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            block = lines[i:j]
            out.append(
                dict(
                    heading=heading,
                    context="\n".join(para).strip()[-1200:],
                    header=_cells(block[0]),
                    rows=[_cells(b) for b in block[2:]],
                    raw="\n".join(block),
                )
            )
            para, i = [], j
            continue
        elif line.strip():
            para.append(line)
        elif para and para[-1]:
            para.append("")
        i += 1
    return out


# -- reading cells ----------------------------------------------------------


def parse_tokens(text: str) -> int | None:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*", text.replace(",", ""))
    if not m:
        return None
    return int(float(m.group(1)) * _TOKENS.get(m.group(2).lower(), 1))


def context_tokens(context: str) -> int | None:
    """The token count the paragraph before a table names, if it names one."""
    found = {
        parse_tokens(m)
        for m in re.findall(
            r"\b(\d+(?:\.\d+)?\s*[kKM]|\d{4,7})\s+(?:tokens|rows)\b", context
        )
    }
    found.discard(None)
    return found.pop() if len(found) == 1 else None


def parse_time(part: str) -> tuple[float | None, str | None]:
    """A cell part's microseconds, or why it has none (``"out of memory"``)."""
    text = re.sub(r"[*`]", "", part).strip()
    if re.search(r"out of memory|\bOOM\b", text, re.I):
        return None, "out of memory"
    if re.search(r"\d\s*[-–]\s*\d", text):  # a range over models, not a time
        return None, None
    m = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    if not m:
        return None, None
    return float(m.group().replace(",", "")), None


def _pct_speedup(pct: float) -> float:
    """Speedup from a time difference in percent (positive: slower)."""
    return 100.0 / (100.0 + pct)


def parse_ratio(cell: str, style: str) -> dict | None:
    """``{"speedup", "lo", "hi"}`` (the kernel over the baseline; > 1 is
    faster) from a summary cell: ``3.49x``, ``0.98x (0.91-1.16x)``,
    ``4.2-12.7x faster``, ``2% faster to 24% slower (geomean 10%)``, or a
    time multiple (``style="time_multiple"``, ``1.27``)."""
    text = re.sub(r"[*`]", "", cell).strip()
    if text in ("", "-", "--", "—", "n/a"):
        return None
    if style == "time_multiple":
        m = re.fullmatch(r"([\d.]+)x?", text)
        return dict(speedup=1 / float(m.group(1)), lo=None, hi=None) if m else None
    m = re.fullmatch(
        r"([\d.]+)x(?: faster)?(?:\s*\(([\d.]+)\s*[-–]\s*([\d.]+)x?\))?", text
    )
    if m:
        lo, hi = (float(m.group(2)), float(m.group(3))) if m.group(2) else (None, None)
        return dict(speedup=float(m.group(1)), lo=lo, hi=hi)
    m = re.fullmatch(r"([\d.]+)\s*[-–]\s*([\d.]+)x(?: faster)?", text)
    if m:
        return dict(speedup=None, lo=float(m.group(1)), hi=float(m.group(2)))
    if "%" not in text:
        return None
    geo = None
    m = re.fullmatch(r"(.*?)\s*\((?:geomean\s*)?([-+]?[\d.]+)%\)", text)
    main = m.group(1) if m else text
    words = re.findall(r"\b(faster|slower)\b", main)
    # Percentages ("2% faster", "-7%", "4-21% slower"), each with the word
    # after it, or else the next word along ("10% to 14% slower"). A word
    # sets the sign; without one the sign is the cell's own.
    pcts = []
    for lo, hi, word in re.findall(
        r"([-+]?\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?%\s*(faster|slower)?", main
    ):
        pcts += [[float(lo), word]] + ([[float(hi), word]] if hi else [])
    pending = ""
    for p in reversed(pcts):
        pending = p[1] = p[1] or pending
    diffs = [
        -abs(v) if w == "faster" else (abs(v) if w == "slower" else v) for v, w in pcts
    ]
    if m:
        g = m.group(2)
        g_val = float(g)
        if not g.startswith(("-", "+")) and words and set(words) == {"faster"}:
            g_val = -g_val
        geo = _pct_speedup(g_val)
    if not diffs:
        return dict(speedup=geo, lo=None, hi=None) if geo else None
    speedups = sorted(_pct_speedup(d) for d in diffs)
    if len(speedups) == 1 and geo is None:
        return dict(speedup=speedups[0], lo=None, hi=None)
    return dict(speedup=geo, lo=speedups[0], hi=speedups[-1])


# -- mapping tables ---------------------------------------------------------


def _series(word: str) -> str:
    word = word.lower()
    if word in ("compile", "torch.compile"):
        return COMPILE
    if word.startswith("inductor_triton") or word == "this":
        return KERNEL
    return word


def classify(header: str) -> tuple:
    """What a column of a bench-style table holds, from its header."""
    s = re.sub(r"[`*]", "", header).strip()
    low = re.sub(r"\s*\(us\)$|\s+us$", "", s.lower())
    if low in ("tokens", "t", "rows"):
        return ("tokens",)
    m = re.fullmatch(
        r"(native|compile|torch\.compile|inductor_triton(?: \(draft\))?|this)\s+"
        r"(fwd|bwd)(?:\s*/\s*(bwd|fwd\+bwd))?",
        low,
    )
    if m:
        rev = "draft" if "draft" in m.group(1) else None
        passes = [m.group(2)] + ([m.group(3)] if m.group(3) else [])
        return ("val", [(_series(m.group(1)), rev, p) for p in passes])
    m = re.fullmatch(
        r"(fwd|bwd)\s+(native|compile|torch\.compile|inductor_triton|this)", low
    )
    if m:
        return ("val", [(_series(m.group(2)), None, m.group(1))])
    m = re.fullmatch(r"(fwd|bwd) vs (native|torch\.compile)", low)
    if m:
        return ("ratio", [(_series(m.group(2)), None, m.group(1))])
    if low.startswith("host fwd: native / compile / inductor_triton"):
        return (
            "val",
            [(NATIVE, None, "host"), (COMPILE, None, "host"), (KERNEL, None, "host")],
        )
    if re.fullmatch(r"host us \(native / inductor_triton\)", low):
        return ("val", [(NATIVE, None, "host"), (KERNEL, None, "host")])
    return ("case", s)


def auto_spec(table: dict) -> dict | None:
    kinds = [classify(h) for h in table["header"]]
    values = [k for k in kinds if k[0] in ("val", "ratio")]
    if len(values) < 2:
        return None
    spec = dict(
        kind="ratio" if all(k[0] == "ratio" for k in values) else "data",
        case_cols=[i for i, k in enumerate(kinds) if k[0] == "case"],
        cols={i: k[1] for i, k in enumerate(kinds) if k[0] in ("val", "ratio")},
        ratio="speedup",
    )
    tok = [i for i, k in enumerate(kinds) if k[0] == "tokens"]
    if tok:
        spec["tokens_col"] = tok[0]
    return spec


def apply_spec(table: dict, spec: dict, op: str | None) -> tuple[list, list, list]:
    """Records (times), ratios, and problems from one table."""
    records, ratios, problems = [], [], []
    kind = spec.get("kind", "data")
    split = spec.get("split", r"\s*/\s*|\s*->\s*|,\s+")
    tokens_default = spec.get("tokens", context_tokens(table["context"]))
    if "tokens" in spec:
        tokens_default = spec["tokens"]
    case_cols = spec.get("case_cols", [])
    last_case: list[str] = [""] * len(table["header"])
    last_tokens = None
    ragged = [
        r for r, row in enumerate(table["rows"]) if len(row) != len(table["header"])
    ]
    if ragged and not spec.get("ragged_ok"):
        problems.append(
            f"{table['id']}: rows {ragged} have a different cell count than the header"
        )
    for r, row in enumerate(table["rows"]):
        row = row + [""] * (len(table["header"]) - len(row))
        for c in case_cols:
            if row[c]:
                last_case[c] = row[c]
        row_op = op
        if "op_col" in spec:
            m = re.search(spec["op_from"], re.sub(r"\*", "", row[spec["op_col"]]))
            row_op = m.group(1) if m else None
        if "case" in spec:
            case = spec["case"]
        elif "case_from" in spec:
            m = re.search(spec["case_from"], row[case_cols[0]])
            case = m.group(1).strip() if m else row[case_cols[0]]
        elif case_cols:
            parts = [re.sub(r"[`*]", "", last_case[c]) for c in case_cols]
            fmt = spec.get("case_format")
            case = fmt.format(*parts) if fmt else " · ".join(p for p in parts if p)
        else:
            case = "all cases" if kind == "ratio" else ""
        case = spec.get("case_prefix", "") + case
        tokens = tokens_default
        if "tokens_col" in spec:
            t = parse_tokens(re.sub(r"[`*]", "", row[spec["tokens_col"]]))
            if t is not None:
                last_tokens = t
            tokens = last_tokens
        if "tokens_from" in spec:
            m = re.search(spec["tokens_from"], case)
            tokens = int(m.group(1)) if m else tokens
        row_series = (None, None)
        if "row_series_col" in spec:
            label = row[spec["row_series_col"]]
            for pattern, val in spec["row_series"].items():
                if re.search(pattern, label):
                    row_series = val
                    break
            else:
                continue
        if row_op is None:
            problems.append(f"{table['id']} row {r}: no op")
            continue
        for c, entries in spec["cols"].items():
            cell = re.sub(r"\([^)]*\)", "", row[c]) if kind == "data" else row[c]
            parts = (
                re.split(split, cell.strip()) if split and len(entries) > 1 else [cell]
            )
            for e, part in zip(entries, parts):
                series, rev, pss = e[0], e[1], e[2]
                tok = e[3] if len(e) > 3 and e[3] is not None else tokens
                if series is None:
                    series, rev = row_series
                base = dict(
                    op=row_op,
                    case=case,
                    tokens=tok,
                    rev=rev,
                    src=table["id"],
                    raw=row[c].strip(),
                )
                if kind == "ratio":
                    style = e[4] if len(e) > 4 else spec.get("ratio", "speedup")
                    parsed = parse_ratio(part, style)
                    if parsed:
                        ratios.append(dict(base, baseline=series, pass_=pss, **parsed))
                    continue
                value, error = parse_time(part)
                if value is None and error is None:
                    continue
                metric = "host_us" if pss == "host" else "gpu_us"
                records.append(
                    dict(
                        base,
                        series=series,
                        pass_="fwd" if pss == "host" else pss,
                        metric=metric,
                        value=value,
                        error=error,
                    )
                )
    for rec in records + ratios:
        rec["pass"] = rec.pop("pass_")
        if rec["tokens"] is None:
            problems.append(f"{table['id']}: no token count for {rec['case']!r}")
            break
    return records, ratios, problems


# -- ops --------------------------------------------------------------------


def op_of_pr(pr: dict, ops: dict) -> str | None:
    if pr["number"] in PR_OPS:
        return PR_OPS[pr["number"]]
    m = re.match(r"^inductor_triton: (?:add an? )?(\w+) backend$", pr["title"])
    if m and m.group(1) in ops:
        return m.group(1)
    m = re.match(r"^(\w+): add the inductor_triton backend$", pr["title"])
    return m.group(1) if m and m.group(1) in ops else None


# -- main -------------------------------------------------------------------


def _duplicates(prs: dict[int, dict]) -> dict[int, int]:
    """PRs merged into a stack branch and landed again on main under the same
    title: the main copy is kept."""
    by_title: dict[str, list[int]] = {}
    for n, pr in prs.items():
        by_title.setdefault(pr["title"], []).append(n)
    duplicate_of = {}
    for numbers in by_title.values():
        main = [
            n
            for n in numbers
            if prs[n]["baseRefName"] == "main" and prs[n]["state"] == "MERGED"
        ]
        for n in numbers:
            if main and n not in main and prs[n]["state"] != "OPEN":
                duplicate_of[n] = main[0]
    return duplicate_of


def collect(repo: str, cache: Path, refresh: bool) -> dict:
    ops = interface_ops()
    prs = fetch_prs(repo, cache, refresh)
    duplicate_of = _duplicates(prs)
    pr_meta, sources, records, ratios, excerpts, problems = {}, {}, [], [], [], []
    for n in sorted(prs):
        pr = prs[n]
        op = op_of_pr(pr, ops)
        url = pr.get("url") or f"https://github.com/{repo}/pull/{n}"
        merged = (pr["mergedAt"] or "")[:10] or None
        pr_meta[n] = dict(
            number=n,
            title=pr["title"],
            state=pr["state"],
            url=url,
            base=pr["baseRefName"],
            op=op,
            created=pr["createdAt"][:10],
            merged=merged,
            updated=pr["updatedAt"][:10],
            duplicate_of=duplicate_of.get(n),
        )
        if n in duplicate_of:
            continue
        body = pr["body"] or ""
        table_ops: dict[int, set] = {}
        for k, table in enumerate(tables(body)):
            table.update(id=f"pr{n}.t{k}", pr=n)
            spec = SPECS.get(table["id"])
            if spec is not None and spec.get("auto"):
                spec = {**(auto_spec(table) or {}), **spec}
            elif spec is None:
                spec = auto_spec(table)
            if spec is None:
                continue  # not a perf table (property lists, before/after code)
            content = spec.get("kind", "data")
            if content == "skip":
                continue
            source = dict(
                kind="pr-table",
                content=content,
                label=f"#{n} · table {k + 1}",
                date=merged or pr["updatedAt"][:10],
                url=url,
                pr=n,
                op=op,
                heading=table["heading"],
                context=table["context"],
                raw=table["raw"],
                note=spec.get("note"),
            )
            if content == "excerpt":
                source["ops"] = spec["ops"]
            else:
                recs, rats, probs = apply_spec(table, spec, spec.get("op", op))
                records += recs
                ratios += rats
                problems += probs
                source["ops"] = sorted({r["op"] for r in recs + rats})
                if not recs and not rats:
                    problems.append(f"{table['id']}: mapped but yielded nothing")
            table_ops[k] = set(source["ops"])
            sources[table["id"]] = source
        # The PR's results sections, verbatim, under each op they cover.
        k = 0
        for heading, text in sections(body):
            n_tables = len(tables(text))
            covered = set().union(
                *(table_ops.get(k + i, set()) for i in range(n_tables))
            )
            k += n_tables
            if not (_PERF_HEADING.search(heading) or covered):
                continue
            covered |= {op} if op else set()
            if not op:  # an infra PR: also the ops its prose names
                covered |= {o for o in ops if re.search(rf"\b{o}\b", text)}
            if covered and text.strip():
                excerpts.append(
                    dict(
                        pr=n,
                        heading=heading,
                        ops=sorted(covered),
                        markdown=text.strip(),
                    )
                )

    # Op status from the PRs: on main once an op PR merged into main (even
    # before this checkout pulls it), else open while one is open. PR_OPS's
    # early PRs added kernels that #14 removed again.
    status = {}
    for name in ops:
        mine = [p for p in prs.values() if op_of_pr(p, ops) == name]
        if any(
            p["state"] == "MERGED"
            and p["baseRefName"] == "main"
            and p["number"] not in PR_OPS
            for p in mine
        ):
            status[name] = "merged"
        elif any(p["state"] == "OPEN" for p in mine):
            status[name] = "open"
    # Kernel READMEs' Performance sections from the newest PR adding one, for
    # kernels this checkout doesn't have (render.py reads the others).
    readmes = {}
    for name, info in ops.items():
        if info["merged"]:
            continue
        mine = sorted(
            (
                p
                for p in prs.values()
                if p["state"] != "CLOSED" and op_of_pr(p, ops) == name
            ),
            key=lambda p: p["number"],
        )
        path = f"torchtitan_kernels/kernels/inductor_triton/{name}/README.md"
        text = _git_show(mine[-1]["headRefOid"], path) if mine else None
        perf = perf_section(text) if text else None
        if perf:
            readmes[name] = dict(
                source=f"#{mine[-1]['number']}", path=path, markdown=perf
            )
    for rec in records + ratios:
        for key, value in list(rec.items()):
            if isinstance(value, float) and not math.isfinite(value):
                rec[key] = None
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    now = datetime.datetime.now(datetime.timezone.utc)
    return dict(
        schema=1,
        description=(
            f"Perf tables from {len(prs)} PR descriptions of {repo}, "
            f"collected {now.date()} (main {commit}). GB300 unless a source says otherwise."
        ),
        banner=_BANNER,
        generated=now.isoformat(timespec="seconds"),
        repo=repo,
        commit=commit,
        sources=sources,
        records=records,
        ratios=ratios,
        prs=pr_meta,
        op_status=status,
        excerpts=excerpts,
        readmes=readmes,
        problems=problems,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", default="SherlockNoMad/torchtitan_kernels")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "torchtitan_kernels_dashboard",
        help="where PR descriptions are cached",
    )
    parser.add_argument("--refresh", action="store_true", help="refetch every PR")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "history.json",
    )
    args = parser.parse_args()
    data = collect(args.repo, args.cache, args.refresh)
    args.output.write_text(json.dumps(data, indent=1) + "\n")
    print(
        f"{len(data['records'])} times, {len(data['ratios'])} summary ratios, "
        f"{len(data['sources'])} tables, {len(data['excerpts'])} excerpts from "
        f"{len(data['prs'])} PRs -> {args.output}"
    )
    for problem in data["problems"]:
        print("  problem:", problem)


if __name__ == "__main__":
    main()
