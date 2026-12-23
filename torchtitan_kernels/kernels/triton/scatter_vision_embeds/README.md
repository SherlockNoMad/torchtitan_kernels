# kernels/triton/scatter_vision_embeds

The `triton` backend of
[`interfaces.scatter_vision_embeds`](../../../interfaces/scatter_vision_embeds.py):
hand-written Triton kernels (`kernels.py`) that write packed vision features
over their placeholder runs, run as custom ops by a `TritonOp`
(`__init__.py`).

Native clones `inputs_embeds` and runs one slice copy per run. Its backward
is autograd's: one zero-filled `[V, D]` vision gradient per run, each added to
the sum, so the backward's traffic grows with the runs times the vision rows.
These kernels run one pass over the tokens each way:

- Forward: each output row is its vision row, cast to `inputs_embeds`' dtype,
  for a run row, and its `inputs_embeds` row otherwise; every element is read
  once, from one of the two. A program copies one block of up to 2048
  columns of one row: it finds the row's run, then loads the block from that
  row's one source, every load in flight at once. (Programs that copied all
  the column blocks of a few rows, one after another, each block's loads
  waiting for the store before it, took 3.4x as long at 16 tokens.)
- Backward: each gradient row goes to `inputs_embeds`' gradient, as +0.0 for
  a run row, and a run row also goes to its vision row of `vision_embeds`'
  gradient, cast to its dtype. With two entries or more in
  `vision_positions`, a -0.0 there is written +0.0, as native's sum of
  zero-padded gradients does; with one, it stays -0.0.

A row finds its run in a run table: the non-empty runs sorted by start
(start, length, first vision row), then padding runs past the last token.
The forward builds it on the host and checks the runs. A launch takes it one
of two ways:

- Up to 32 runs (`vision_positions` entries) go as kernel arguments, which
  each row scans. Each value `v` goes as `2v + 3` (odd and at least 3), so
  Triton, which specializes an integer argument that is 1 or a multiple of
  16, compiles one kernel per argument count (4, 8, 16 or 32) rather than per
  layout.
- More go as int32 on the GPU, which each row binary-searches. The forward
  copies the table from pinned memory without blocking the host (a CUDA
  graph captured around the forward keeps that memory for its replays), and
  the backward reuses it. The copy costs about 10 us on the GPU before the
  forward kernel can start, which is why the arguments carry small batches'
  runs (4096 tokens hold 11 images).

Every launch turns off fp fusion and denormal flushing.

## Inputs

`covers` takes contiguous CUDA `inputs_embeds [T, D]` (T >= 1) and
`vision_embeds [V, D]`, each bf16, fp16 or fp32. Other inputs raise
`ValueError`, as do runs that don't consume exactly V vision rows (native's
error), leave the sequence or overlap. A non-contiguous gradient is copied
contiguous first.

## Numerics

| Backend | Deterministic | Bitwise | Batch invariant |
|---|---|---|---|
| `triton` | yes | yes | no |

Bitwise with native: the kernels only copy, cast (round to nearest even, as
`.to()` does) and zero, and keep native's -0.0 rule. Checked at both Qwen3.6
flavors' D on packed image-caption layouts (one image to 36), runs at the
first and last tokens, out of start order, adjacent and empty, every pair of
bf16, fp16 and fp32 inputs, a non-contiguous gradient, and past 2^31 elements
(450,000 tokens and 435,000 vision rows at D = 5120, with 3 runs and with
40), forward and backward, for both ways of passing the runs. Not batch
invariant, as native isn't: the vision gradient keeps a -0.0 only when the
batch holds one entry.

## Performance

`benchmarks/bench.py scatter_vision_embeds` on GB300, both Qwen3.6 flavors,
packed as the tests pack them (one image up to 256 tokens, 3 at 1k and 2k,
11 at 4k, 151 at 64k): the time ratio of the `triton` kernels to the other
backend.

Training (`--tokens 4096 16384 65536`, forward and backward, 6 cases):

| | fwd geomean | fwd worst | bwd geomean | bwd worst |
|---|---:|---:|---:|---:|
| vs `torch.compile` | 0.188 | 0.623 | 0.115 | 0.506 |
| vs native | 0.315 | 0.422 | 0.015 | 0.071 |

RL (`--regime rl`: the forward under inference mode, 16 to 8192 tokens, 12
cases), by the kernel's CUPTI device time:

| | fwd geomean | fwd worst |
|---|---:|---:|
| vs `torch.compile` | 0.726 | 1.006 |
| vs native | 0.441 | 0.585 |

From 16 to 256 tokens the forward takes 1.8 to 3.0 us, as long as
`torch.compile`'s one kernel or less (at worst 1.83 against 1.82 us, at 16
tokens of the 35B-A3B), and 100 back-to-back calls in a CUDA graph take 1.1
to 1.8 us each. Native's backward grows with the images times the vision
rows: 1.8 s at 256k tokens of the 27B, where these kernels take 1.1 ms.
`torch.compile` unrolls the runs, and slows with them too (97 ms forward at
256k).
