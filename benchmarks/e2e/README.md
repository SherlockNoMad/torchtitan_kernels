# End-to-end benchmark: native eager vs kernel overrides

For the production distributed configs of every model variant (tier 1: the
variant's reference config, one per variant; tier 2: the others), `run.py` trains a few
steps of one rank of the config's full world on one GPU, under torchtitan's fake
process group, and compares:

- **native**: torchtitan's eager code, no `local_compile` region, no kernel;
- **all**: every torchtitan `@kernel_override` point this repo has a bitwise
  kernel for ([`e2e_kernels.py`](e2e_kernels.py)), each on a backend bound
  explicitly: `triton`, else `inductor_triton`, whichever the interface declares
  bitwise with native (many interfaces default to `native`). An op with no such
  backend counts as "no kernel";
- **only:<name>**: one override at a time, for each one the model calls, which
  attributes the gain to the kernels.

It records per step the wall time (device synchronized), peak allocated and
reserved memory, the loss and grad norm as exact floats, and the GPU's SM
clock, power draw and throttle reasons at the step's edges; per run, the GPU
it ran on (index and UUID). The step is torchtitan's step alone: the recipe's
profiler is off and metrics log at step 1 only (both in the run's metadata). A deterministic
run of native and of all (4 steps each) checks that loss and grad norm are
bitwise identical, and so is each parameter's gradient (this rank's shard,
hashed as the optimizer receives it): loss and grad norm alone can miss a
difference in small gradients. Accelerator (CUDA) graphs are on wherever the recipe allows
them; a case whose run fails with graphs reruns without and says so.

A bound kernel can still run native's code: an interface's kernel backend runs
`native_<op>` for inputs its kernels don't take (`covers`), and a few triton
backends run native's backward ops for a non-contiguous tangent. The result is
the same bits, so the bitwise check can't tell; the step then times native.
Each run counts, per step and per override, the calls that did, and records
each distinct input signature (shapes, strides, dtypes, scalars), which names
the layout or specialization the kernel lacks
([`e2e_fallbacks.py`](e2e_fallbacks.py)); the page shows them in red on the
override's row. `E2E_STRICT_KERNELS=1` makes a run fail on the first one
instead, with its signature. `tests/test_no_native_fallback.py` checks the
same statically: every bound backend takes every `MODEL_DIMS` entry's inputs.

Under the fake process group collectives do nothing, so a step is the rank's
compute and host time: the gains here are upper bounds for a real run, where
communication also takes time.

## Cases

[`e2e_cases.py`](e2e_cases.py) lists them, with their layouts. Its
`PRIORITY_CASES` names the configs that matter most, most important first:
`run.py` runs only them by default, and the dashboard shows them on their own
tab, in that order.
[`e2e_recipes/`](e2e_recipes) holds each case's recipe: torchtitan's verified
recipe with the changes one GPU needs (test tokenizer and dataset, one
microbatch per step, Dist-MoE scratch sized for the fake EP peers). With
pipeline parallelism a case runs the last stage, which computes the loss, or
the stage its `pp_rank` names; a stage other than the last records the -1
sentinel for its loss, so its bitwise check compares the grad norm alone.

## Requirements

- torchtitan: [SherlockNoMad/torchtitan](https://github.com/SherlockNoMad/torchtitan)
  branch `kernel-override-all` (the kernel-override mechanism and every fork
  PR that declares a point).
- PyTorch nightly and Triton as in this repo's manifests, plus `torchao`,
  `torchvision`, `transformers`, `tokenizers` (< 1.0, as torchtitan pins),
  [`dist_moe`](https://github.com/meta-pytorch/dist_moe), `attn_gym` and
  `spmd_types`.

## Running

```bash
export E2E_TORCHTITAN=/path/to/torchtitan          # kernel-override-all checkout
export E2E_PYTHON=/path/to/python                  # default: the current one
export E2E_PYTHONPATH=/path/to/overlay             # optional extra packages
# optional: a command that picks a free GPU and sets CUDA_VISIBLE_DEVICES
export E2E_GPU_RUN=/path/to/gpu_run.sh
python benchmarks/e2e/run.py OUT --gpus 0,1,2,3   # the priority cases
python benchmarks/e2e/collect.py e2e.json OUT [OUT2 ...]
python benchmarks/dashboard/render.py RUN.json --e2e e2e.json -o dashboard.html
```

`--cases` defaults to the 23-config priority set (`PRIORITY_CASES`);
`--cases all` runs every case, and `--cases a,b` the cases named.

`run.py` resumes: a run whose `OUT/<case>/<run>/e2e.json` finished without an
error is not repeated. Several machines can each run a subset of `--cases` into
their own `OUT`; `collect.py` merges the directories. A repeat pass
(`run.py OUT2 --timing-only`: the timing runs, no deterministic runs) gives
the case another GPU's set; `collect.py` compares within one GPU (below), and
takes the bitwise pairs from one directory. Cases run longest first (with
`--cases all`, the priority cases ahead of the rest), by the times in
`--estimate e2e.json` (an earlier `collect.py` output), else by a rough static
order. `--per-run`
schedules each run on its own, any free GPU per run, as before the repeats.

## Timing: one GPU per case, A/B/A

The GPUs of a host differ: power-capped (here at 1200 W of 1400 W), the same
work runs 1-2.6% faster on some than on others, by an amount that depends on
the workload. So a case runs on one GPU, every run of it (with `E2E_GPU_RUN`,
one picker call holds the GPU for the whole case), in this order:

    native, all, native-det, all-det, only:<name> ..., all.rep2, native.rep2

A repeat is `<run>.rep<k>`, in its own directory. `collect.py` takes native as
the mean of `native` and `native.rep2`, all as the mean of `all` and
`all.rep2`, on the same GPU (by UUID), and compares a one-override run with
the native runs on its GPU. The case's noise floor is the larger relative
difference of the two pairs: above 1% the case is flagged (drift), and an
attribution gain smaller than twice the floor is marked within noise (gray on
the page). A comparison that can't stay on one GPU says so (`cross_gpu`);
older results, which don't record their GPU, collect as before (the fastest
repeat across `OUT` dirs), marked `unpaired`.

What this rests on (all vs native gain, in points of the native step):

- **The GPU dominates.** On a dedicated host, with 43-step runs, pairs on one
  GPU agreed within 0.04-0.5 points (Flux, Llama 3 8B, DeepSeek V3, Muse
  Spark); pairs across GPUs scattered 0.14-3.6 points. On a shared host, one
  kernel made Qwen3 14B look 2.2% slower only because native kept landing on
  the fastest GPU; on one GPU, A/B/A, it was neutral.
- **More steps barely help.** On one GPU, the gain from 5 timed steps matched
  the gain from 40 within 0.3-1 point. Slow steps depend on the data: they
  come at the same step in every run, native and kernels alike. What remains
  is per process, about 0.5-1 point, with rare outliers (one all run was 12%
  slower than its two repeats), which the repeats catch. `--steps` is 13: 3
  warm-up and 10 timed, a margin for periodic slow steps.
- **Host-bound cases stay noisy.** With accelerator graphs off a case swings
  about 5 points even on one GPU; isolation from other runs doesn't change a
  GPU-bound (graphs on) case.

Before its timed steps, a timing run waits (up to `--gpu-wait`, 600 s) for
other sessions' processes to leave its GPU, then goes on and records the wait
(`gpu_wait_s`).

Host-bound cases (accelerator graphs off) time how fast the main thread runs,
so each run pins its threads to its GPU's NUMA node, and a machine-wide
reader-writer lock keeps their timed steps from overlapping another run's
startup and warm-up, or another graphs-off run's timed steps (`e2e_host.py`;
`E2E_PIN=0`, `E2E_GATE=0` turn them off). Startups overlap each other, and the
timed steps of a run with graphs on hold nothing (a busy host doesn't move a
GPU-bound step), so a host's lanes stay busy. Don't mix this version with an
older one on the same host: older versions used other lock files.

A step that shares its GPU with another job's process (nvidia-smi, at the step's
start and end) is left out of the step time while three timed steps remain;
otherwise the timing is marked `shared_gpu`, and `run.py` sets the run aside
(`<run>.shared<k>`) and runs it again, up to `E2E_SHARED_RETRIES` (2) times.
A run that runs out of memory is set aside and run again the same way, with
accelerator graphs still on: only a failure other than out of memory makes
`native` fall back to graphs off (another job's memory on the GPU used to be
recorded as a case that can't use graphs).
