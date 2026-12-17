# Perf dashboard

One self-contained HTML page with every kernel's speedup over `torch.compile`
and over native, at the shapes the models run (`MODEL_DIMS`) and at each token
count. You can drill down into an op, a model shape, a case and the run behind
every number. The page is built from `bench.py` runs, kept in files or in an
S3 store that every runner uploads to.

## Use

Benchmark on the GPU, as in [`../README.md`](../README.md), then render:

```bash
python benchmarks/bench.py --all --json run.json
python benchmarks/dashboard/render.py run.json            # -> benchmarks/dashboard/dashboard.html
```

`render.py new.json old.json ...` merges several runs into one page. Rendering
needs no GPU or torch. Open the output in any browser;
it makes no network requests.

### A shared store

Runs can accumulate in one S3 bucket (or any store that speaks S3) instead of
files, so that a run on one machine serves everyone and nobody reruns it:

```bash
export TORCHTITAN_KERNELS_BENCH_STORE=s3://bucket/prefix
python benchmarks/bench.py swiglu --upload                    # benchmark, then upload the run
python benchmarks/dashboard/store.py upload run.json          # upload a --json run
python benchmarks/dashboard/render.py                         # every run in the store
```

Each run is a new object, `runs/<date>/<started>-<run id>.json`, written
only if that key doesn't exist, so runners upload at once without
conflicts and no run overwrites another. boto3 (`pip install boto3`) finds the
endpoint and credentials the usual way: `~/.aws/config` or the `AWS_*`
variables. If an upload fails, `bench.py` keeps the run in a local file and
prints the command to retry.

## What the page shows

- **Overview.** One row per op and one column per token count (4K, 16K, 64K,
  256K). Each cell holds the geomean speedup of `inductor_triton` over the
  model cases measured there, the slowest-to-fastest case, and the case count.
  Filters set the model, the pass (fwd, bwd, or fwd + bwd summed per case),
  the baseline, the token count, and a search. Interfaces with no kernel
  numbers are listed below the table.
- **Model filter.** It keeps only the interfaces the model runs (from
  `MODEL_DIMS`), including those with no numbers yet, and only the cases that
  cover its shapes.
- **Op page.** Speedup by token count. A grid of every `MODEL_DIMS` shape by
  token count. The model cases at one token count, with times, speedups,
  % roofline and host time. Click a case to see it across token counts and
  runs. Below that, the runs those numbers come from.

**Merging runs.** Each number on the page is the newest result for its op,
case, token count, pass and backend: a time, or an error such as out of
memory. A run may cover one kernel, one token count or one backend, as
hill-climbing runs do; it replaces just those numbers. A speedup divides the
case's newest baseline time by its newest kernel time, and the case's row
names the baseline's run when it is another. `render.py` keeps only the newest
results, so the page doesn't grow with the number of runs.

**Models and families.** `bench.py` records the `MODEL_DIMS` keys each case
covers. The keys are grouped into families and models for the model filter
("Qwen3.6 27B (TP4) k_norm" is Qwen3.6, model Qwen3.6 27B). A new family
needs its spellings in `meta._FAMILY_SPELLINGS`; `tests/test_dashboard.py`
checks that every key has one.

## Data format

Schema 1, as written by `bench.py --json`: a JSON object with

| Key | |
|---|---|
| `schema` | `1` |
| `description` | optional text shown under the title |
| `sources` | run id -> run (below) |
| `records` | one number each (below) |

A **run** (`"kind": "bench"`) has a `label`, its `date` and `started` time, a random `run_id`,
the `ops` it measured, and its `environment`: the GPU, compute capability,
torch, Triton, the commit, the roofline bandwidths, the reps and the command.

A **record**:

| Field | |
|---|---|
| `op` | the interface |
| `case` | label, e.g. `"Qwen3 8B (+1) · F=12288"` |
| `models` | the `MODEL_DIMS` keys the case covers |
| `tokens` | token count |
| `series` | the backend: `native`, `torch.compile`, `inductor_triton` |
| `pass` | `fwd` or `bwd` |
| `metric` | `gpu_us`, `host_us` (forward) or `pct_roofline` |
| `value` | the number, or `null` with `error` (`"out of memory"`) |
| `raw` | the number as text, or the error |
| `src` | its run id |

## Files

| File | |
|---|---|
| `render.py` | runs -> `dashboard.html` |
| `store.py` | the S3 store: upload, list and read runs |
| `template.html` | the page; the data is inlined into it |
| `meta.py` | what the repo says: interfaces, `MODEL_DIMS`, model families |
