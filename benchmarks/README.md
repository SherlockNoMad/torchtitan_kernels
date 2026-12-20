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

Without `--tokens` it runs 4k, 16k, 64k and 256k tokens.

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
| `fwd_us`, `bwd_us` | Mean GPU time over 50 CUDA-graph replays of the forward (on inputs that don't require grad: an `inductor_triton` kernel's no-grad forward, `torch.compile`'s inference graph), and of the backward alone, the fastest and slowest 10% left out: the forward runs once, and the graph replays `autograd.grad(..., retain_graph=True)`. A CUDA graph removes host launch overhead; L2 is flushed before each replay, so inputs come from DRAM. Not the median: a launch after a flush takes one of a few times about 2 us apart, and the median jumps between them from run to run. Forward-only ops have no backward columns. |
| `fwd_%roofline`, `bwd_%roofline` | The minimum bytes moved over GPU time, as a percentage of the DRAM roofline in the header: the device's theoretical bandwidth, memory clock x 2 x bus width. The forward reads every tensor input and writes the outputs; the backward reads the tangents and every input and writes the gradients. The header also gives what an elementwise kernel reading and writing 1 GiB reaches, the practical ceiling for a memory-bound op (88% of the roofline on GB300). |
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

## Adding an op

An op's test cases normally read `(num_tokens, dims)`, and then nothing is
needed. A test whose cases carry more (a layout, a dtype, a call site)
overrides `model_case(model, dims, num_tokens)` to return the case that
`MODEL_DIMS[model]` runs. The contract's `test_model_cases` builds and runs
every model's case, so these stay valid.
