# Perf dashboard

One self-contained HTML page with every kernel's speedup over `torch.compile`
and over native, at the shapes the models run (`MODEL_DIMS`) and at each token
count. You can drill down into an op, a model shape, a case and the run behind
every number. The page is built from `bench.py --json` runs.

## Use

Benchmark on the GPU, as in [`../README.md`](../README.md), then render:

```bash
python benchmarks/bench.py --all --json run.json
python benchmarks/dashboard/render.py run.json            # -> benchmarks/dashboard/dashboard.html
```

`render.py new.json old.json ...` puts several runs on one page. Each op and
token count shows the newest run with numbers there, and the op page lists
every run. Rendering needs no GPU or torch. Open the output in any browser;
it makes no network requests.

`--e2e e2e.json` adds the end-to-end page from
[`../e2e/collect.py`](../e2e/collect.py)'s output (see
[`../e2e/README.md`](../e2e/README.md)):

```bash
python benchmarks/dashboard/render.py run.json --e2e e2e.json
```

Without it the page is the kernels' alone, as before.

## What the page shows

- **Overview.** One section per kernel backend: `inductor_triton` kernels,
  then hand-written `triton` kernels. An op with both is in both, tagged
  with the other. Each section has its own summary tiles and a table with one
  row per op and one column per token count (4K, 16K, 64K, 256K). Each cell
  holds the geomean speedup of that backend over the model cases measured
  there, the slowest-to-fastest case, and the case count. Filters set the model, the pass (fwd or bwd),
  the baseline ("Kernel vs": torch.compile, native, or roofline, below), the
  token count, and a search. Next to each op name, tags
  give its kernel's declared numerics (`interfaces/numerics.py`):
  deterministic, bitwise with native, batch-invariant (a check mark when it
  claims one, a cross in red when it doesn't; a backend that doesn't claim
  one counts its kernels that do). Interfaces with no kernel numbers are
  listed below the sections.
- **Roofline view** ("Kernel vs: roofline"). Each cell is the kernel's share
  of the DRAM roofline instead of a speedup: bench.py's `pct_roofline`, `100 *
  bytes / us / 1e3 / dram_roofline_gbps`, where the bytes are what a pass must
  move (forward: inputs and outputs; backward: tangents, inputs and gradients)
  and the peak is the run's `environment.dram_roofline_gbps`. Over cases the cell takes the geomean, as the
  speedups do: a case moves the same bytes on every backend, so two backends'
  geomean shares are their geomean speedup apart. The colors run from full red at 0%
  (headroom) through neutral at 50% to full blue at 100% of the roofline, the
  speedup views' diverging colors, flat above 100%. The legend and a bar in
  each cell mark the plain-copy ceiling, `elementwise_gbps /
  dram_roofline_gbps` (a measured copy, about 88% on GB300: the practical
  maximum). The tiles give the median op, the ops below 50%, and the highest
  and lowest op at the selected pass and token count; "most headroom first"
  orders the rows by the selected token count. On an op page the chart and the
  case table show every backend's share (native, torch.compile and the kernel,
  on the same cases), and the speedup views have a "kernel % roofline" column.
  The roofline is memory only. An op whose time includes real compute (a
  matrix multiply inside, much math per byte) or is a few µs (launch latency)
  sits far below it without memory headroom: the view says so, and tags "GEMM
  inside" an interface whose module multiplies matrices (`einsum`, `matmul`,
  `@`, ...; `meta._calls_gemm`). bench.py records no flop counts, so other
  compute-bound ops aren't tagged. Over 100% means the byte count includes
  bytes the kernel doesn't move (an input it reads in part, a backward that
  doesn't read every input).
- **RL shapes** (the "Shapes" switch, when a run has `bench.py --regime rl`
  records). The columns become the RL generator's token counts (16 to 8K),
  forward only. Where a run has the kernels' device time (`kernel_us`, from
  CUPTI; repeatable to about 1%, where `gpu_us` moves in steps of about 2 µs
  at these sizes), this view compares on it, and its roofline is
  `kernel_pct_roofline`. The choice is per case: every backend of a case
  (kernel, torch.compile, native) uses `kernel_us` when all of them have it,
  else `gpu_us`, so a kernel time is never divided by an event time. The
  cells, tiles, op page charts and case table follow it; the view says so,
  and a case that fell back to `gpu_us` (or a cell with one) is marked `*`.
  Data without `kernel_us`, and the training view (also its op pages' charts
  at the RL token counts), stay on `gpu_us`.
- **Model filter.** It keeps only the interfaces the model runs (from
  `MODEL_DIMS`), including those with no numbers yet, and only the cases that
  cover its shapes.
- **Op page.** For one kernel backend (the section the op was opened from;
  an op with both has a switch). Speedup by token count. A grid of every `MODEL_DIMS` shape by
  token count. Each backend's declared numerics, and under `inductor_triton`
  each of its kernels (specializations): what it declares
  (`FrozenRegion.numerics`) and the measured cases dispatched to it. The model
  cases at one token count, with times, speedups, % roofline, host time and
  the kernel each ran on (an op with both backends shows both). Click a case
  to see it across token counts and runs. Below that, every run with numbers
  for the op.

- **End-to-end** (with `--e2e`; a tab next to the kernels, `#/e2e`).
  Native eager training steps against the same steps with every kernel
  override, one production config per model variant, on one rank of the
  config's world under the fake process group (collectives do nothing, so
  the gains are upper bounds for a real run). Summary tiles, then one row per
  case: model, layout and world size, tokens per step, accelerator graphs,
  step time of both and the speedup (colored on the kernels' diverging
  scale, capped at 1.5x), the case's noise floor (how much its repeats on
  one GPU differ; in red with a drift flag above 1%),
  peak allocated and reserved memory of both (an
  increase over native highlighted in red), the bitwise check of loss and
  grad norm against eager (a check mark, in red what differs, or "not
  checked"), and the overrides it calls. A model that calls no override
  (`no_override_called`) runs native's code in both runs: it shows both step
  times but "no override called" in gray for the speedup, and the overall geomean leaves it out. A case's page (`#/e2e/case/<case>`) has its config (training sizes,
  trainer, graphs with the documents bound or why they fell back, the
  recipe's `local_compile` regions, every parallelism and training setting),
  every step's time, memory, the bitwise check (the deterministic runs' result,
  the first step where loss or grad norm differ or where a run diverged, and
  beneath it the timed default-mode runs', where only a match means something),
  and the attribution: each override alone, its op (linked to the op's page
  when the page has its numbers), its gain in ms and as a share of the native
  step (in gray when within twice the case's noise floor, a comparison
  across GPUs in red), errors in red, and the declared points the model calls that have no
  kernel yet. "By override" and an override's page (`#/e2e/override/<name>`)
  give the cases each override runs in and its gain in each.

  With the timing runs' profiles (collect.py's `profile`), the attribution
  shows where the gain comes from instead, a table with a row per override,
  largest saving first:

  | Override | Native fwd / bwd / recompute (ms) | Kernel fwd / bwd / recompute (ms) | Saved (ms) | Attributed (% of step) | One-override run |
  |---|---|---|---|---|---|
  | offset_rmsnorm | 128.1 / 236.4 / 125.6 | 7.7 / 15.8 / 11.8 | 454.8 | 3.43% ±0.01 | +2.87% |

  The noise is the larger spread between the two runs of a side; a gain
  within twice it is gray. An override the profiles can't attribute (a host
  sync, host-bound kernels) is gray with "not used", and its one-override
  run gives its gain ("not run" in red until it runs). Older data without the
  kernel's phases shows its total. Below the rows: the sum of the attributed
  gains and the measured gain (every override together, A/B/A). Above them,
  a line with the measured gain and the noise floor, the attributed sum, the
  gap between them (hover: the kernels outside every override whose time
  changed most; they slow down as the power-capped GPU lowers its clock),
  the host sync and the bitwise verdict; then a thin bar of the attributed
  gains, largest first (the tail as "other overrides", gray within their
  noise), with a mark at the measured gain and the gap striped. In the cases
  list, "▸ by override" under a case's override count shows the same below
  its row, on both end-to-end tabs; "By override" and an override's page
  give the attributed gain with its noise. Data without profiles shows as
  before.

  Under an override's name, "▸ kernels" (where collect.py's rows carry
  attribute.py's `kernels`) expands its row into the kernels behind its
  figures, by phase: for fwd, bwd and recompute, native's kernels and the
  kernel's, each with its device time and launches per step, the longest
  first (the 8 longest per side and phase, the rest as "other kernels (k)"),
  so the kernel's forward and backward kernels show apart. A name drops
  `void `, its template arguments and its parameters, keeping a template's
  first argument that names something (an elementwise kernel's functor, the
  kernel inside cutlass's wrapper):
  `at::native::vectorized_elementwise_kernel<…, BinaryFunctor, …>`; hover it
  for the full name. It shows on a case's page and in the cases list's
  expanded rows; data without the kernels shows no toggle.

- **End-to-end (Pri)** (`#/e2e/priority`; when some case has a `priority`
  rank, from `PRIORITY_CASES` in [`e2e_cases.py`](../e2e/e2e_cases.py)). The
  End-to-end list for the priority configs alone, in rank order rather than
  grouped by model (a column click sorts as there); its geomean counts each
  priority config once.

A speedup always divides two times from the same run.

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

A **run** (`"kind": "bench"`) has a `label`, its `date` and `started` time,
the `ops` it measured, its `environment` (the GPU, compute capability,
torch, Triton, the commit, the roofline bandwidths, the reps and the
command), and `kernels`: each op's `inductor_triton` specializations, in
manifest order, with what each declares (`{"is_deterministic": ..., ...}`).

A **record**:

| Field | |
|---|---|
| `op` | the interface |
| `case` | label, e.g. `"Qwen3 8B (+1) · F=12288"` |
| `models` | the `MODEL_DIMS` keys the case covers |
| `tokens` | token count |
| `series` | the backend: `native`, `torch.compile`, `inductor_triton`, `triton` |
| `kernel` | `inductor_triton` only: the specialization the case dispatched to |
| `pass` | `fwd` or `bwd` |
| `metric` | `gpu_us`, `host_us` (forward) or `pct_roofline`; a `--regime rl` record can also be `kernel_us` or `kernel_pct_roofline` (forward: its kernels' device time, [`../README.md`](../README.md#what-it-measures)) |
| `value` | the number, or `null` with `error` (`"out of memory"`) |
| `raw` | the number as text, or the error |
| `src` | its run id |

The **e2e JSON** (`"schema": "e2e/1"`) is
[`collect.py`](../e2e/collect.py)'s; its `summarize()` documents the fields.
The page carries it as is (less a case's `host`, which older outputs had),
and takes the warm-up step count from its `warmup_steps`.

## Files

| File | |
|---|---|
| `render.py` | runs -> `dashboard.html` |
| `template.html` | the page; the data is inlined into it |
| `meta.py` | what the repo says: interfaces, `MODEL_DIMS`, model families |
