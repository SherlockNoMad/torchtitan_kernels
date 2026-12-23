# Benchmarks

`bench.py` measures any op in [`interfaces/`](../torchtitan_kernels/interfaces/README.md)
on every backend, at the dims its models run. Ops need no benchmark script of
their own, because every interface already has what one would encode:

- one signature, `op(*primals, backend=...)`, with autograd for the backward;
- realistic inputs: the op's test builds them with torchtitan's layouts
  (`make_inputs`);
- production shapes: `MODEL_DIMS`, with the token count given on the command
  line.

## Use

On the GPU to measure (an idle one), with torchtitan importable:

```bash
python benchmarks/bench.py attn_output_gate --tokens 16384 --csv out.csv
```

Without `--tokens` it runs 4k, 16k, 64k and 256k tokens, forward and
backward: the trainer's shapes. `--regime rl` runs an RL generator's shapes
instead, and `--regime both` runs both (see
[RL generator shapes](#rl-generator-shapes)).

```
NVIDIA GB300, torch 2.16.0a0+git3c53c6f; DRAM roofline 7928 GB/s; an elementwise kernel reaches 6964 GB/s (88%)

attn_output_gate
models                  dims        tokens          backend  fwd_us  fwd_%roofline  bwd_us  bwd_%roofline  host_fwd_us
Qwen3.5 0.8B (+1)       H=8 V=256    16384           native   117.9           21.5    99.5           42.5         20.0
Qwen3.5 0.8B (+1)       H=8 V=256    16384    torch.compile    38.0           66.8    56.5           74.9         23.1
Qwen3.5 0.8B (+1)       H=8 V=256    16384  inductor_triton                                                             No frozen specialization fits inputs [((16384, 8, 256), (2048, 256, 1), torch.bf
Qwen3.5 4B (+4)         H=16 V=256   16384           native   222.4           22.8   179.4           47.2         20.6
Qwen3.5 4B (+4)         H=16 V=256   16384    torch.compile    64.7           78.5   103.6           81.7         25.2
Qwen3.5 4B (+4)         H=16 V=256   16384  inductor_triton    68.7           73.9   101.5           83.4         78.4
```

There is one row per backend for each distinct case the models run, at each
token count. Models that run the same case share a row, shown as `(+N)`. The
backends are `native`, then `torch.compile` (the native reference compiled by
Inductor for the case's exact shapes, `dynamic=False`: the bar a generated
kernel aims for), then the op's other backends. A few ops' kernels need an
Inductor option for their numerics, such as `strict_pointwise` to compute as
eager does (bitwise with native, or close enough to it); their tests record it
in `COMPILE_OPTIONS`, and their `torch.compile` compiles with it too. A
backend that rejects the inputs shows its error instead of numbers, and a case
that doesn't fit in GPU memory shows `out of memory`.

## What it measures

| Column | Meaning |
|---|---|
| `fwd_us`, `bwd_us` | Mean GPU time over 50 CUDA-graph replays of the forward, and of the backward alone, the fastest and slowest 10% left out: the forward runs once, and the graph replays `autograd.grad(..., retain_graph=True)`. A CUDA graph removes host launch overhead; L2 is flushed before each replay, so inputs come from DRAM. Not the median: a launch after a flush takes one of a few times about 2 us apart, and the median jumps between them from run to run. Forward-only ops have no backward columns. |
| `fwd_%roofline`, `bwd_%roofline` | The minimum bytes moved over GPU time, as a percentage of the DRAM roofline in the header: the device's theoretical bandwidth, memory clock x 2 x bus width. The forward reads every tensor input and writes the outputs; the backward reads the tangents and every input and writes the gradients. The header also gives what an elementwise kernel reading and writing 1 GiB reaches, the practical ceiling for a memory-bound op (88% of the roofline on GB300). |
| `fwd_kernel_us`, `fwd_kernel_%roofline` | `--regime rl` only. The device time of the forward's kernels per call, from CUPTI through `torch.profiler`: the durations of every kernel, memset and memcopy in one replay of the same CUDA graph, after the same L2 flush, summed; the mean over 50 replays, the fastest and slowest 10% left out, and the roofline percentage at that time. It leaves out the graph launch and the gaps between kernels, so a kernel's difference of well under 2 us shows here, where `fwd_us` at a few microseconds sits on one of the 2 us steps and can move a step between runs. A call's kernels are those CUPTI correlates with its graph launch; the flush runs outside the graph. The profiler slows long calls a little (2-3% for native `residual_sum_and_offset_rmsnorm` at 8192 tokens), so a call of hundreds of microseconds can read above `fwd_us`. |
| `host_fwd_us` | Host time per forward call, launches queued without syncs: what a step without CUDA graphs pays per call. |

The header records the GPU and torch version; `--csv` writes every row, for
comparing runs.

## Dashboard

`--json run.json` writes the run in the format of the
[perf dashboard](dashboard/README.md): each number with its case's models, and
the run's GPU, torch, Triton and commit. `--all` runs every op with a backend
besides `native`. Then render the page, one self-contained HTML file:

```bash
python benchmarks/bench.py --all --json run.json
python benchmarks/dashboard/render.py run.json
```

`--all` takes about 50 minutes on one GB300. On a machine with several
identical idle GPUs, `--gpus N` splits a run across N of them. Each (op, token
count) is a job, the longest first, run in a new process on the next free GPU,
and the output is the run one GPU would give, in the same order:

```bash
python benchmarks/bench.py --all --gpus 4 --json run.json  # about 14 minutes on four GB300s
```

The longest job, swiglu at 256k tokens, takes about 11 minutes by itself, so
more GPUs don't make `--all` much faster than that.

## RL generator shapes

In RL, the generator runs the same model code as the trainer (TorchTitan's
model inside vLLM), forward only, at much smaller token counts. A kernel that
wins at 16k tokens can lose at 64, and RL compares the generator's logprobs
with the trainer's, so the forward has to hold up at both. `--regime rl` times
each case forward only, under `torch.inference_mode()` as the generator runs
it, at these token counts (`--rl-tokens` overrides them):

| Tokens | Regime | Where it comes from |
|---|---|---|
| 16, 64, 256, 1024 | decode | one new token per running sequence: the count is the number of sequences one generator DP rank decodes at once |
| 2048, 8192 | prefill | prompt tokens, run in chunks of at most `max_num_batched_tokens` per engine step (2048 by default, 8192 in DAPO Math 30B-A3B); one step can also mix prefill and decode tokens up to that cap |

The decode counts span what the RL recipes in `torchtitan_recipes/rl` schedule.
Each generator DP rank's engine admits up to `max_num_seqs` sequences: twice
its share of the rollouts in flight, rounded up to a power of two
(`Generator.Config.resolve_max_num_seqs`), capped by the token budget and by
KV-cache space. For example:

| Recipe | Generator | Rollouts in flight per DP rank | `max_num_seqs` | Token budget | Context |
|---|---|---|---|---|---|
| DAPO Math, Qwen3 30B-A3B, 8k | 1 x (DP 4, EP 4) | 2560 / 4 = 640 | 2048 | 8192 | 8k |
| SLAKE, Muse Spark 816B-A42B (mm, LoRA) | 3 x (DP 2, TP 4, EP 8) | 4096 / 6 = 683 | 2048 | 2048 | 8k |
| Terminal-Bench, Qwen3.5 35B-A3B | 2 x (DP 2, TP 2, EP 4) | 1280 / 4 = 320 | 1024 | 2048 | 64k |
| DAPO Math, Muse Spark 816B-A42B, GB300 | 1 x (DP 4, TP 4, EP 16) | 64 / 4 = 16 | 32 | 2048 | 64k |

Rollouts in flight are (`target_offpolicy_steps` + 1) x
`num_prompts_per_train_step` x `num_samples_per_prompt`. A long-context recipe
decodes a few sequences per rank, and a large asynchronous one hundreds; as
rollouts finish, the count falls toward the tail of each batch. The generator
also captures one CUDA graph per size and pads each step up to the next one:
1, 2, 4, then every 8 up to 248, every 16 from 256 to 1024, then 1536 to 4096
every 512, up to the token budget (`_default_capture_sizes` in
`torchtitan/rl/generator/vllm/config.py`).

On the [dashboard](dashboard/README.md), a run with the RL shapes gets a
*Shapes* switch: *RL generator* shows these token counts, forward only, in
place of the trainer's.

What these numbers leave out:

- Dims are `MODEL_DIMS`, the training layout's rank-local dims. A generator
  with another tensor-parallel degree (Muse Spark: TP 4) splits heads and
  hidden dims differently.
- Each case compiles for its exact token count (`dynamic=False`), and L2 is
  flushed before each replay. The generator compiles once with a dynamic token
  count, reuses the graphs across sizes, and runs one op after another in a
  CUDA graph, where a decode step's small inputs may still be in L2.
- Attention: its time also depends on the KV context each sequence attends
  over (decode at batch 16 x 64k, 256 x 8k, ...), which a token count alone
  doesn't describe.
- Kernel overrides don't run in RL yet: `torchtitan.rl` refuses
  `override.kernels` in both the controller and `generate.py`. These rows show
  what a kernel would gain there.

## Adding an op

An op's test cases normally read `(num_tokens, dims)`, and then nothing is
needed. A test whose cases carry more (a layout, a dtype, a call site)
overrides `model_case(model, dims, num_tokens)` to return the case that
`MODEL_DIMS[model]` runs. The contract's `test_model_cases` builds and runs
every model's case, so these stay valid.
