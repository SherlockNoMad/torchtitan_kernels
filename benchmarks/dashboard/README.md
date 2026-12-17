# Perf dashboard

One self-contained HTML page with every kernel's speedup over `torch.compile`
and over native, at the shapes the models run (`MODEL_DIMS`) and at each token
count. You can drill down into an op, a model shape, a case and the source of
every number. The page is data-agnostic: `render.py` takes data files from a
`bench.py` run, from the numbers posted in PR descriptions, or both.

## Use

From a benchmark run (on the GPU, as in [`../README.md`](../README.md)):

```bash
python benchmarks/bench.py --all --json run.json
python benchmarks/dashboard/render.py run.json            # -> benchmarks/dashboard/dashboard.html
```

From the perf tables in PR descriptions (needs `gh`, logged in):

```bash
python benchmarks/dashboard/collect_history.py            # -> benchmarks/dashboard/history.json
python benchmarks/dashboard/render.py history.json
```

`render.py run.json history.json` puts both on one page. Rendering needs no
GPU. When torch imports, it groups models the way `bench.py` does (by
`model_case`); otherwise it groups models with equal dims. Open the output in
any browser; it makes no network requests.

## What the page shows

- **Overview.** One row per op and one column per token count (4K, 16K, 64K,
  256K). Each cell holds the geomean speedup of `inductor_triton` over the
  model cases one source measured there, the slowest-to-fastest case, and the
  case count. Filters set the model, the pass (fwd, bwd, or fwd + bwd summed
  per case), the baseline, the token count, kernel status, and a search.
- **Model filter.** It keeps only the interfaces the model runs (from
  `MODEL_DIMS`), including those with no kernel yet, and only the cases
  measured on its shapes.
- **Op page.** Speedup by token count. A grid of every `MODEL_DIMS` shape by
  token count. The model cases at one token count, with times, speedups,
  % roofline and host time; click a case to see it across token counts and
  sources. Every source with numbers for the op. What the PRs and the kernel
  README say.

**How a number is chosen.** Each (op, token count) cell uses one source: the
newest `bench.py` run with numbers there; else the op's own PRs' tables,
newest first; else other PRs' tables. A speedup always divides two times from
the same source. When no source has per-case times, a PR's summary row stands
in; it is hatched on the page.

**Which shapes a case covers.** A `bench.py` run lists each case's models, so
this is exact. For PR tables, the case label is matched against the op's
`MODEL_DIMS` keys:
- a key or a role it names, plus the keys `bench.py` groups with it (its
  "(+N)");
- else a model;
- else a family;
- else `X=n` dims.

Cases that name none of these are left out under a model filter, and
`render.py` lists them. A new model family needs its spellings in
`meta._FAMILY_SPELLINGS` (`tests/test_dashboard.py` checks every key).

## Data format

Schema 1: a JSON object, written by `bench.py --json` and
`collect_history.py`.

| Key | |
|---|---|
| `schema` | `1` |
| `description`, `banner` | optional text shown under the title |
| `sources` | source id -> `{"kind": "bench" \| "pr-table", "label", "date", ...}` |
| `records` | one number each (below) |
| `ratios` | summary speedups posted in PRs (below) |
| `prs`, `op_status`, `excerpts`, `readmes` | optional; PR metadata, op status from PRs, PR results sections and kernel README sections |

A **record**:

| Field | |
|---|---|
| `op` | the interface |
| `case` | label, e.g. `"Qwen3 8B (+1) · F=12288"` |
| `models` | optional: the `MODEL_DIMS` keys the case covers |
| `tokens` | token count |
| `series` | the backend: `native`, `torch.compile`, `inductor_triton`, ... |
| `rev` | `null` for the source's own state; a label (`"before #57"`) for an earlier revision it compares against |
| `pass` | `fwd`, `bwd` or `fwd+bwd` |
| `metric` | `gpu_us`, `host_us` (forward) or `pct_roofline` |
| `value` | the number, or `null` with `error` (`"out of memory"`) |
| `raw` | the number as the source wrote it |
| `src` | its source id |

A **ratio** has `op`, `case`, `tokens`, `baseline`, `rev`, `pass`, `raw`, `src`
and the kernel's `speedup` over the baseline (above 1 is faster), with `lo` and
`hi` when the source gives a range.

A `bench` source's `environment` records the GPU, torch, Triton, the commit
and the command. A `pr-table` source has its `pr`, `url`, `heading`, the
paragraph before it (`context`), the table as posted (`raw`), `content`
(`data`, `ratio`, or `excerpt` for experiments shown only as posted) and the
`ops` it covers.

## Reading a new PR's tables

`collect_history.py` reads tables that `bench.py` printed (headers such as
`native fwd / bwd`, `compile fwd`, `fwd vs torch.compile`) on its own. It
reports any table it can't read, a row whose cell count doesn't match its
header, and a number without a token count. Give such a table a spec in
`history_specs.py`; the module's docstring has the format.

## Files

| File | |
|---|---|
| `render.py` | data files -> `dashboard.html` |
| `template.html` | the page; the data is inlined into it |
| `meta.py` | what the repo says: interfaces, `MODEL_DIMS`, model families, case coverage |
| `collect_history.py`, `history_specs.py` | PR descriptions -> data file |
