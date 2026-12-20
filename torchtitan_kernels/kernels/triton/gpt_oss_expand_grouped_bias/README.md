# kernels/triton/gpt_oss_expand_grouped_bias

The `triton` backend of
[`interfaces.gpt_oss_expand_grouped_bias`](../../../interfaces/gpt_oss_expand_grouped_bias.py):
hand-written Triton kernels (`kernels.py`) that expand gpt-oss's per-expert
bias `[E, O]` over the routed rows `[R, O]`, with the gradient of the bias.

Native computes each expert's row count (`diff` of the offsets), appends a
zero bias row for the tail, and runs `repeat_interleave` with
`output_size`. That builds an int64 row index and gathers with
`index_select`. Its backward is `index_add` into a zero `[E + 1, O]`
gradient: atomics in no fixed order, or under deterministic algorithms a
sorted `index_put_` with `accumulate` that adds each expert's rows one at a
time in row order.

These kernels run one launch forward and one backward:
- Forward: each program writes a tile of 8 rows by 1024 columns, and
  consecutive programs take consecutive column strips of a row block, so
  the programs in flight write one contiguous span of the output. A program
  finds the expert of its first and last row by comparing them with every
  expert's row end. If one expert owns all 8 rows (in every row block but
  at most E), it loads that expert's bias strip (L2-resident) once and
  stores it to each row; otherwise each row loads its own expert's strip.
  Tail rows get +0. The output is written once, at 95-99% of the DRAM
  roofline from 64k tokens up. At 4k and 16k tokens (59-93%) it takes 1 to
  1.5 us more than the same tiles stored without loads: a program reads the
  offsets, then the bias, before its first store, and the first programs
  read them from DRAM.
- Backward: one warp per (64-column strip, expert) walks the expert's rows
  in row order. It adds each row in fp32 and rounds to the bias dtype after
  each add, as native's deterministic `index_put_` does. It loads 128 rows
  (bf16) or 64 rows (fp32) before adding them, since every add depends on
  the previous one. Tail rows are never read.

The backward is a chain of dependent adds per column, so the expert with the
most rows bounds its time. A bf16 walk runs at about 27 cycles per row on
its own. The test inputs' expert loads are uneven: the largest expert owns
about twice the mean. With them, the backward reaches 22-54% of the DRAM
roofline with 16 local experts (gpt-oss 20b at EP2, 120b at EP8), and
41-78% with 128.

The forward and backward run as custom ops, as `TritonOp` runs them. The
autograd function is the package's own, because `TritonOp` saves every
output for the backward. This op's `[R, O]` output would then stay alive
until the backward, though the backward reads only `offsets_E`; native saves
only its row index.

## Inputs

A contiguous bf16 or fp32 CUDA `bias_EO` `[E, O]` with 1 <= E <= 1024 and
O >= 1, a contiguous int32 `offsets_E` `[E]` on its device, and
`output_rows` >= 0. `kernels.covers` checks them; the interface raises
`ValueError` for other inputs. As in torchtitan's contract, `offsets_E` must
be non-decreasing and `output_rows` >= `offsets_E[E - 1]`; neither is
checked, since checking would sync with the host.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | under deterministic algorithms, on the target below | the forward copies bits; the backward adds in native's deterministic order with its roundings. Without deterministic algorithms native's atomics have no fixed order; row order is one of the orders they can take. |
| Batch invariant | yes | each output row is a copy; only the bias gradient sums over rows, as native's does |

For bf16 the compiler emits bf16 adds (`HADD2.BF16`), which round the exact
sum once. Native rounds the fp32 sum to bf16. The two agree because fp32
has more than twice bf16's precision plus two bits, so the double rounding
is harmless.

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Nothing checks the target at run time.

Verified on that target against native under deterministic algorithms,
every bit compared, all bitwise:
- the backward, 472 runs: every model's (E, O), bf16 and fp32, at 4, 68
  and 16384 rows (1, 17 and 4096 tokens), 2 seeds each of six kinds of
  inputs: normal values with uneven expert loads, balanced loads,
  NaN/inf/-0 gradients (with a NaN and a -inf bias), gradients near the
  largest finite value (sums overflow to inf), denormal gradients, and
  exact values that round to ties. At 262144 rows (65536 tokens), 1 seed of
  the first and third kinds. Tail rows (700 rows, 37 of them tail, E = 6,
  O = 384), a single expert, all rows tail, and zero rows. 1048576 rows
  (262144 tokens, past 2^31 elements) at E = 16, O = 5760 in bf16 and
  E = 128, O = 5760 in fp32;
- the forward, 162 runs: every model's (E, O), bf16 and fp32, at 4, 60, 64,
  68 and 16384 rows (1, 15, 16, 17 and 4096 tokens) with normal biases and
  with NaN, inf and -0 biases, and at 262144 rows with normal biases; every
  model's (E, O) at 1048576 rows (past 2^31 elements) in bf16; tail rows,
  a single expert, all rows tail, zero rows, experts that own no rows,
  E = 1000 and 1024, and O = 1, 250, 384 and 1025.

`tests/test_gpt_oss_expand_grouped_bias.py` checks each claim at the test
cases and every model at 4096 tokens. It also checks that the backward
saves only `offsets_E`, and that torchtitan's override point routes to the
kernel.

## Performance

`python benchmarks/bench.py gpt_oss_expand_grouped_bias` on GB300 (bf16,
the bias under FSDP mixed precision; native without deterministic
algorithms), microseconds at 16k tokens:

| Model | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| gpt-oss 20b w13 | E=32 O=5760 | 141.9 / 391.6 | 147.5 / 578.2 | 102.9 / 167.8 |
| gpt-oss 20b w2 | E=32 O=2880 | 96.9 / 238.0 | 80.3 / 446.5 | 55.5 / 100.8 |
| gpt-oss 20b w13 (EP2), 120b w13 (EP8) | E=16 O=5760 | 139.7 / 431.8 | 149.3 / 625.1 | 102.9 / 194.2 |
| gpt-oss 20b w2 (EP2), 120b w2 (EP8) | E=16 O=2880 | 95.8 / 264.6 | 80.5 / 518.1 | 55.7 / 170.5 |
| gpt-oss 120b w13 | E=128 O=5760 | 155.7 / 323.7 | 155.4 / 405.5 | 104.9 / 138.3 |
| gpt-oss 120b w2 | E=128 O=2880 | 105.5 / 186.0 | 86.5 / 225.0 | 55.9 / 86.7 |

Over every model at 4k to 256k tokens:
- forward: 1.11x to 2.73x native's speed (geomean 1.55x), and 0.68x
  `torch.compile`'s time (geomean, at most 0.71x);
- backward: 1.51x to 2.45x native's speed (geomean 2.09x), and 0.30x
  `torch.compile`'s time (geomean, at most 0.74x);
- together: 1.49x to 2.25x native (geomean 1.90x).

Native's backward under deterministic algorithms, the only mode where
these kernels are bitwise with it, takes 2.2 to 14 ms in bf16 at 16k tokens
(`triton.testing.do_bench`).
