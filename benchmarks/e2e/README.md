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
- each override's gain: the device time its kernels save, from a profiled
  native and all run; **only:<name>**, one override at a time, where the
  profiles can't attribute it ([Attribution](#attribution)).

It records per step the wall time (device synchronized), peak allocated and
reserved memory, the loss and grad norm as exact floats, and the GPU's SM
clock, power draw and throttle reasons at the step's edges; per run, the GPU
it ran on (index and UUID). The step is torchtitan's step alone: the recipe's
profiler is off and metrics log at step 1 only (both in the run's metadata). The
bitwise check asks whether all gives native's loss and grad norm, bit for bit,
at every step, and each parameter's gradient (this rank's shard, hashed): loss
and grad norm alone can miss a difference in small gradients. It reads the
timing runs when they reproduce: `native` and `native.rep2`, and `all` and
`all.rep2`, each give the same loss and grad norm at every step and the same
gradients after their last step (hashed after it, outside the timed steps).
Then native eager is reproducible in default mode, and native vs all compares
the overrides alone. Else (atomics, nondeterministic kernels) a deterministic
run of native and of all (4 steps each, gradients hashed every step) decides,
and the verdict says which pair differed and where. Accelerator (CUDA) graphs
are on wherever the recipe allows them; a case whose run fails with graphs
reruns without and says so.

Where the timing runs don't reproduce, a **shadow run** (`all-shadow`, 4
steps; [`e2e_shadow.py`](e2e_shadow.py)) also gives a verdict per override,
which needs neither native eager to reproduce nor deterministic mode to run.
Each call of a bound kernel also runs its op's `native` backend on the same
inputs and compares the outputs bit for bit (integer views: NaN payloads and
-0 vs +0 count); in backward both rerun their forward on the saved inputs and
backpropagate the same output gradients, and the input gradients are
compared. The bound kernel's outputs and gradients go on, so the step is the
`all` run's step plus the comparisons. The counts stay on the device, one row
per call signature, so accelerator graphs capture them and every replay
counts too; the run reads them once per step. Per override `e2e.json`
records the comparisons, how many differed forward and backward, the largest
difference, the outputs or inputs that differed and the first mismatching
signature (`shadow`), and `collect.py` the case's verdict per override
(`shadow`). `--run all-shadow` adds the run to any case. Calls that match
don't make the model match: an output in another layout (strides, noted per
signature) or gradients that native's ops send an input's producer one by
one, added there in another order than the kernel's single sum, can still
change downstream bits.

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
  branch `kernel-override-profile-tags`
  ([#42](https://github.com/SherlockNoMad/torchtitan/pull/42)): branch
  `kernel-override-all` (the kernel-override mechanism and every fork PR that
  declares a point) plus kernel_override's profiling tags, which attribution
  reads. Without the tags `run.py` stops before any run unless given
  `--no-attribution`.
- PyTorch nightly and Triton as in this repo's manifests, plus `torchao`,
  `torchvision`, `transformers`, `tokenizers` (< 1.0, as torchtitan pins),
  [`dist_moe`](https://github.com/meta-pytorch/dist_moe), `attn_gym` and
  `spmd_types`.

## Running

```bash
export E2E_TORCHTITAN=/path/to/torchtitan          # kernel-override-profile-tags checkout
export E2E_PYTHON=/path/to/python                  # default: the current one
export E2E_PYTHONPATH=/path/to/overlay             # optional extra packages
# optional: a command that picks a free GPU and sets CUDA_VISIBLE_DEVICES
export E2E_GPU_RUN=/path/to/gpu_run.sh
# optional: a CUDA >= 13.1 compat driver for every run (Attribution)
export E2E_LD_LIBRARY_PATH=/usr/local/cuda-13.1/compat
python benchmarks/e2e/run.py OUT --gpus 0,1,2,3   # the priority cases
python benchmarks/e2e/collect.py e2e.json OUT [OUT2 ...]
python benchmarks/dashboard/render.py RUN.json --e2e e2e.json -o dashboard.html
```

`--cases` defaults to the 23-config priority set (`PRIORITY_CASES`);
`--cases all` runs every case, and `--cases a,b` the cases named.

`run.py` resumes: a run whose `OUT/<case>/<run>/e2e.json` finished without an
error is not repeated. Several machines can each run a subset of `--cases` into
their own `OUT`; `collect.py` merges the directories. A repeat pass
(`run.py OUT2 --timing-only`: the timing runs, no bitwise check) gives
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

    native, all, only:<name> ..., all.rep2, native.rep2[, native-det, all-det]

The deterministic pair runs only when the timing runs don't reproduce bit for
bit (above); it isn't timed, so it sits outside the A/B/A bracket.

A repeat is `<run>.rep<k>`, in its own directory. `collect.py` takes native as
the mean of `native` and `native.rep2`, all as the mean of `all` and
`all.rep2`, on the same GPU (by UUID), and compares a one-override run with
the native runs on its GPU. The case's noise floor is the larger relative
difference of the two pairs: above 1% the case is flagged (drift), and a
one-override gain smaller than twice the floor is marked within noise (gray on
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

## Attribution

Each override's gain comes from the timing runs themselves, not one run per
override. Each of the four timing runs (`native`, `all`, `all.rep2`,
`native.rep2`) runs one more step after its timed ones with the torch
profiler on (`trace.json.gz`; with accelerator graphs on, a replay of the
graph captured in the warm-up). That step is recorded apart
(`profiled_steps` in `e2e.json`) and no step time, noise floor or drift
reads it. Every call of a declared function is tagged `ko::<name>` by
torchtitan's `kernel_override` itself (SherlockNoMad/torchtitan#42; the
ranges are recorded only while the profiler runs), and
[`attribute.py`](attribute.py) adds up per override the device time of the
kernels its tags cover:

| phase | eager (graphs off) | replayed (graphs on) |
|---|---|---|
| forward | kernels launched inside a `record_function("ko::<name>")` range around the call | kernels captured inside `mark_kernels({"name": "ko::<name>"})` around the call |
| backward | kernels launched inside a `ko::<name>:bwd` range, which hooks on every autograd node the call created open and close around the node's backward | the same annotation plus `autograd_phase: backward`, from `mark_kernels`'s own hooks on those nodes |
| recompute | a call made inside backward (activation remat's replay): a `ko::<name>:rc` range | the annotation with `phase: rc` |

The profiler stamps each replayed kernel with its graph node's annotation
when the trace is exported. Graph annotations need a driver with
`cudaGraphNodeGetToolsId` (CUDA >= 13.1); on an older host driver set
`E2E_LD_LIBRARY_PATH` to a CUDA 13.1 compat driver directory (e.g.
`/usr/local/cuda-13.1/compat`), which `run.py` prepends to
`LD_LIBRARY_PATH` for every run, so every timed run of a pass is on the same
driver. Without annotations a run with graphs on profiles nothing and says
why (`profile_skipped`), and the case's overrides get one-override runs.
The compat driver doesn't move timings: on one GPU, A/B/A (host driver:
native, all, ..., all, native around four runs on the compat driver), Qwen3.5
397B's step times moved by -0.13% (native: 13187 ms on the host driver, 13169
ms on the compat driver) and -0.02% (all: 12083 vs 12080 ms), against noise
floors of 0.42% (host) and 0.48% (compat).

The engine's gradient accumulation between two backward nodes is untagged:
an override that saves accumulation kernels (residual_sum_and_rmsnorm on
Llama 3 8B, 1.8 ms/step) shows that part in the unattributed change, not in
its own gain.

The gain is native's device time minus the kernel's, native the mean over
the profiled steps of `native` and `native.rep2`, the kernel the mean over
`all` and `all.rep2`, on the case's GPU (A/B/A, as the timing). Every run
profiles the same step, so the same data. Its noise is the larger spread
(max - min) of the override's device time between `native` and
`native.rep2` and between `all` and `all.rep2`; a gain within twice its
noise is `within_noise`, like a step-time gain within twice the noise floor.
The one-override rules below read the first pair (`native`, `all`), which
decides the one-override runs before the repeats run. `attribute.py` writes
`OUT/<case>/attribution.json` and prints it (`python
benchmarks/e2e/attribute.py OUT/<case>`; `saved%` there is of the profiled
native step's device-busy time); `collect.py` gives the gain and its noise
as shares of the timed native step, as for a one-override run:

```
qwen3_5_397b_a17b_dist_moe_tp2_ep64: per step (ms), mean of the profiled steps of native + native.rep2 vs all + all.rep2 (1 each, graphs on, same_gpu)
override                               calls  nat fwd  nat bwd  nat rc   kernel    saved  noise  saved%  queued
offset_rmsnorm                             0   128.12   236.44  125.60    35.32   454.84   1.19    3.6%      0%
residual_sum_and_offset_rmsnorm            0    83.43   157.49   78.44    33.08   286.28   0.50    2.2%      0%
silu_gated_rmsnorm                         0    77.66   112.81   77.64    71.05   197.05   0.62    1.5%      0%
partial_rope                               0    46.03    19.50   39.35    11.32    93.56   0.21    0.7%      0%
gdn_split_in_proj                          0    31.68   134.30   31.52   114.94    82.56   0.54    0.6%      0%
shared_expert_gate                         0    19.69    28.42   18.23    16.02    50.32   0.18    0.4%      0%
moe_router_topk                            0    47.55     0.00    0.00     5.27    42.29   0.29    0.3%      0%
swiglu                                     0    10.86    14.93   10.07     7.61    28.25   0.13    0.2%      0%
qwen3_5_attn_output_gate                   0    14.80    10.49   13.23    14.21    24.31   0.14    0.2%      0%
fp32_to_bf16_split                         0     0.00     0.00   13.04     1.36    11.69   0.06    0.1%      0%
gdn_gate                                   0     1.71     2.62    1.58     1.75     4.16   0.02    0.0%      0%
mask_padded_routes                         0     0.63     0.32    0.57     0.63     0.89   0.01    0.0%      0%
native: device 12869.68 (busy 12812.14), attributed 1588.75; host blocked on the device 0.09; ...
all   : device 11880.13 (busy 11823.67), attributed 312.57; host blocked on the device 0.08; ...
```

(Calls are counted in the profiled step's Python, so a graph replay shows
none.) The two runs of a side agreed within 1.2 ms per override here (0.01
points of the step) and on Kimi-VL (0.02 points), so one profiled step per
run is enough. The profiled step and the trace export added 13-15 s to a
242-274 s run here (graphs on) and 8-10 s to a 215-295 s run on Kimi-VL
(graphs off).

Profiling in the timed mode matters. On this case, profiles with graphs on
and with graphs off (an earlier version's separate profiled runs) give 10 of the 12
overrides the same saved time within 3 ms of a 13.4 s step. The two norms
differ by 10 and 13 ms (0.1 points): their backward copies a tensor device to
device, which a graph replay runs as a copy kernel (`memcpy32_post`, 35 ms
per step for offset_rmsnorm) and an eager step on the copy engine (15 ms).
The timed step replays the graph, so the graphs-on figure is the one it sees.
On Llama 3 8B the two modes agree within 1.1 ms.

`queued` (eager kernels only) is the share of the override's native device
time in kernels that started more than 50 us after their launch: they waited
behind other device work, so the device, not the host, bounded the step
there.

**One-override runs where the profiles can't attribute a gain.** With
accelerator graphs on, the timed step replays its kernels and the host can't
hold it up: the profiles attribute every override. With graphs off, the host
can bound the step, and then saved device time doesn't shorten it. `run.py`
then runs `only:<name>` for:

- every override of a case with a host sync: host time blocked on the device
  (synchronize calls, copies to or from pageable memory) above 1% of the
  native step. Seen: under 0.1% without one, 7-8% where pageable copies stall
  the host mid-step (Kimi-VL);
- an override whose native kernels queued for less than 80% of their device
  time. Profiled overrides were either 92-100% queued or, in the vision
  encoder of a host-bound case (Muse Glimmer 1.5 multimodal), 18-27%.

If `native` or `all` has no profile (no graph annotations, a failed export)
or its trace can't be read, every override runs alone. `--no-attribution`
profiles nothing and runs no one-override run. `collect.py` records per
override the gain (`gain_ms`, `gain_pct`), its source (`profile` or
`only-run`, with why the profiles couldn't), the profile's figures, its noise
(`attribution_noise_pct`) and the queued share; the page shows the source
and the noise when hovering a gain.

**Agreement with one-override runs** (13-step `only:<name>` runs, A/B/A on one
GPU; gains in points of the native step; "rank" is Spearman's):

| case | graphs | profiles | overrides | rank | mean error | max error | noise floor | one-override runs left |
|---|---|---|---|---|---|---|---|---|
| qwen3_5_397b_a17b_dist_moe_tp2_ep64 | on | timing runs' profiled step | 12 | 0.81 | 0.30 | 0.56 | 0.24% | 0 |
| qwen3_5_397b_a17b_dist_moe_tp2_ep64 | on | separate profiled runs, graphs on (3 steps) | 12 | 0.81 | 0.30 | 0.56 | 0.24% | 0 |
| qwen3_5_397b_a17b_dist_moe_tp2_ep64 | on | separate profiled runs, graphs off (3 steps) | 12 | 0.81 | 0.28 | 0.48 | 0.24% | 0 |
| kimi_vl_a3b_dist_moe_mm_packed | off | timing runs' profiled step | 11 | 0.91 | 0.42 | 1.02 | 1.53% | 11 (host sync, 7.1%) |
| kimi_vl_a3b_dist_moe_mm_packed | off | separate profiled runs (3 steps) | 11 | 0.91 | 0.42 | 1.01 | 1.53% | 11 (host sync, 7.1%) |
| llama3_8b | on | first version (2 steps, graphs off) | 4 | 1.00 | 0.56 | 1.64 | 0.02% | 0 |
| qwen3_5_9b_varlen_fsdp8 | on | first version (2 steps, graphs off) | 9 | 0.98 | 0.47 | 1.33 | 0.24% | 0 |

The timing runs' profiles and the separate profiled runs agree per override
within 2.4 ms on Qwen3.5 397B and 0.9 ms on Kimi-VL. All but the last two rows
ran on torchtitan's tags; those two came from a first version (2 profiled
steps, their mean, the backward found through the profiler's
forward-backward links) and two passes of one-override runs. Errors at the noise floor are the
one-override runs' as much as the profiles': on Qwen3.5 397B, 8 of the 12
one-override gains are within twice the floor (four of them negative), and
on Kimi-VL 9 of 11.

**Large gains read high.** The profiles count only the override's own kernels.
With memory-bound kernels gone the GPU draws more power and, capped at
1200 W, lowers its SM clock, so the other kernels run a little slower and the
step saves less than the override's kernels do. On one GPU, sampled every
250 ms over the timed steps: Qwen3.5 397B native 1756 MHz, all 1732 MHz;
Kimi-VL native 2042 MHz, all 2003 MHz; Qwen3.5 9B with only
qwen3_5_attn_output_gate (0.5% gain) 1840 MHz, with only offset_rmsnorm (9.3%)
1764 MHz. Of the 13 gains above 1 point in the graphs-on cases above, 11 read
high, by up to 40% (median 16%; e.g. Qwen3.5 397B's offset_rmsnorm 3.43 vs
2.87 points, Llama 3 8B's swiglu 12.95 vs 11.31), and each validated case's
attributed gains sum to 3-26% more than its all-vs-native gain. The numbers
are not scaled; the page marks the gain as an upper bound.
