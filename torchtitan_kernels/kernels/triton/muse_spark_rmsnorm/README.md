# kernels/triton/muse_spark_rmsnorm

The `triton` backend of
[`interfaces.muse_spark_rmsnorm`](../../../interfaces/muse_spark_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for `rms_norm(x, (weight +
gain_center).to(x.dtype))`, or `rms_norm(x)` for the norms without a weight,
run as custom ops by two `TritonOp`s (`__init__.py`).

Native rounds `weight + gain_center` and casts it to x's dtype (one or two
ATen elementwise kernels), then runs torch's fused RMSNorm: on sm_90 and newer,
`torch._native`'s CuTe-DSL kernel, already close to the DRAM roofline. Its
backward runs that kernel's input and weight gradients (a persistent grid
plus a final sum of its partials), and casts the weight gradient to the
weight's dtype. These kernels:

- Forward: a program per row. It sums the row's squares, writes `out` and
  the row's `rstd`, and folds the weight's roundings into the output
  multiply. One program also writes the effective weight in x's dtype,
  which the custom op saves with `rstd` for the backward. At fp32 from 10
  rows per SM and at bf16 without a weight the programs take the rows last
  first: in a training step the rows the kernel before wrote last are still
  in L2, and the rows written last here are the ones the next kernel reads
  first. Each thread reads the weight with its loads in flight together:
  with x, before the sum, at few rows per SM (fp32 below 10, bf16 below
  2); otherwise after the sum, two vectors at a time (four in the
  one-group bf16 shape below), each group's loads before its outputs'
  stores. A load can't be issued ahead of an earlier store, so reading one
  vector at a time between the output's stores made each wait for the one
  before: up to 3 us at 1k rows. bf16 with a weight from 128 rows per SM
  still reads it so.
- Backward without a weight: a program per row writes `grad_x`.
- Backward with a weight: native's persistent grid. Program `b` takes rows
  `b, b + programs, ...`, writes their `grad_x` and adds the weight's
  products into its partial in native's order; `reduce_rows_kernel` sums the
  partials as native's final kernel does. Where the row fits in registers
  (D = 4096 bf16, D = 8192 fp32), the next row is loaded into registers while
  the current one is computed, and the weight stays in registers; at
  D = 8192 bf16 the next row is prefetched into L2 and the weight is read
  from cache.

A program spreads its row over groups of warps, group `h` holding a
contiguous run of each lane's vectors. At the models' D:
- forward: at fp32 two groups (8 of a lane's 16 vectors per thread), from
  10 rows per SM with registers capped at 48 per thread, so that five rows
  fit per SM; at bf16 with a weight two groups (four of a lane's vectors
  per thread), from 2 to 128 rows per SM with a cap of 40 registers (six
  rows per SM at D = 8192, twelve at D = 4096), except where the rows are
  more than one wave of that shape (its rows per SM on every SM) but fit
  one wave of one group capped at 72 registers, which takes one group
  (D = 8192 at 913 to 1064 rows, D = 4096 at 1825 to 2128 on GB300); at
  bf16 without a weight one group;
- input gradient without a weight: two groups (bf16) or four (fp32);
- weighted backward: two where the row fits in registers.

The norm adds in the CuTe-DSL kernel's order, which
[`rmsnorm_order.py`](../rmsnorm_order.py) spells out:
- Each row is split into 16-byte vectors, with the kernel's lanes per row.
- Each lane runs a sequential fp32 fma chain over its vectors. With `H`
  groups of warps the chain runs in `H` passes, pass `p` continuing from
  where group `p - 1` left it (every group runs every pass and keeps only its
  own), so the order doesn't change.
- The lanes combine by halving trees.
- `rstd = rsqrt.approx.ftz(div.rn(sum, D) + eps)`, and the input gradient's
  multiply is contracted as the fused kernel's compiler contracts it:
  `fma(dy, w, -((x * rstd) * mean)) * rstd` with a weight,
  `fma(-(x * rstd), mean, dy) * rstd` without one.
- The weight gradient takes native's grid of `weight_grad_programs` programs,
  one row per step, and its final sum's layout.

Kernels compile with fp fusion off (nothing else is contracted) and without
flushing denormals; indexing is int64. The launch shapes (warps, the group
split, register caps, the order of the rows, prefetching) never change the
bits.

## Inputs

Contiguous bf16 or fp32 `x_TD` `[T, D]` with T >= 1, 16-byte aligned (native's
RMSNorm takes another path otherwise), and no weight or a contiguous bf16 or
fp32 `weight_D` `[D]` (the models pass bf16, or fp32 where FSDP doesn't cast
the norm's weight). D is a multiple of the 16-byte vector from 4096 bf16 or
2048 fp32 elements up to 32 KiB rows: from there native's backward holds at
least 64 bytes of a row per thread, so it reloads `dy * w` from shared
memory, which sets the input gradient's contraction (below it the compiler
contracts the other multiply), and up to there neither direction splits a
row across a CTA cluster. `gain_center` and `eps` are runtime arguments.
`kernels.covers` checks these; the backend raises `ValueError` on other
inputs (native runs them).

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's weight roundings, its fused RMSNorm forward and backward, and its final sum of the weight gradient |
| Batch invariant | yes | each row is computed alone; only the weight gradient sums over rows, in native's order |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1 and Triton 3.9.0. Native's order belongs to torch's fused RMSNorm and
the compiler it is built with; the weight gradient's grid also depends on the
GPU's SM count. Other torch builds, cutlass-dsl versions or GPUs can change
it. Nothing checks the target at run time.

Verified bitwise against native on that target (outputs, `grad_x` and
`grad_weight`):
- every use in `MODEL_DIMS` with its dtypes, `gain_center` and `eps`, and the
  weighted uses also with an fp32 weight (bf16 and fp32 x), at T in {1, 2, 3,
  17, 129, 256, 303, 304, 305, 1000, 3072, 4096, 6144, 9999, 24576} with 3
  seeds, and at T in {4096, 65536} with 14 seeds;
- D in {4096, 4104, 5120, 6144, 8200, 12288, 16384} (bf16) and {2048, 2056,
  3072, 4096, 6144, 8192} (fp32), without a weight and with a bf16 or fp32
  one (other `gain_center` and `eps`), at T in {1, 17, 305, 4096}, 2 seeds;
- inputs scaled by 1e-20, 1e-6, 1e3 and 1e15 (and `eps = 0`) at the models'
  D;
- T = 262144 and 300001 at D = 8192 (2^31 elements and more: int64 offsets),
  bf16 without and with a weight and fp32 with a bf16 weight.

`tests/test_muse_spark_rmsnorm.py` checks each claim at the test cases and
every use at 4096 tokens.

## Performance

### In a training step

`benchmarks/e2e` profiles a step of each config on one GB300. In Muse Spark
816B-A42B Dist-MoE SPMD 256 (6144 rows per rank) the op's kernels take
40.9 ms per step, native's 42.6 ms. Per call, in microseconds:

| Kernel | Calls per step | triton | native |
|---|---|---|---|
| forward, fp32 [6144, 8192], bf16 weight (attention_norm, ffn_norm) | 248 | 70.4 | 71.1 |
| forward, bf16 [6144, 8192], no weight (post_attention_norm, tok_embeddings.norm) | 125 | 26.7 | 29.7 |
| forward, bf16 [6144, 4096], bf16 weight (pre_expert_norm) | 124 | 16.1 | 15.1 |
| backward, fp32, with the weight (attention_norm, ffn_norm) | 124 | 93.8 | 92.6 |

The forward's launch shapes come from that step; `bench.py`, which flushes
L2 and runs each kernel alone, sees neither effect:
- In the backward, the fp32 forward's recompute runs next to FSDP's copies,
  launched on a high-priority stream as 512-thread CTAs of 32 registers per
  thread. A 512-thread CTA of 36 registers per thread doesn't fit where a
  copy's CTA left: with that shape those 62 calls took 144 us, native's 107
  us. Capped at 48 registers on 256 threads, five rows fit per SM and one
  fits in a copy's place: 103.6 us (native 105.9).
- Taking the rows last first reads the end of x, which the kernel before
  just wrote and which is still in L2, before this kernel's writes evict it,
  and leaves the output's first rows in L2 for the kernel after. It took
  ffn_norm's forward, which follows the residual add, from 61.4 to 56.4 us
  (native 58.7), and the norms without a weight (with one 128-thread group
  per row) from 29.7 to 26.7 us; in order they took 29.1. pre_expert_norm
  reads a matmul's output, which fits in L2; there last first took 16.5 us
  and in order 15.8, so bf16 with a weight keeps the rows in order.

These step measurements predate the forward's weight reads in flight
together and bf16's cap of 40 registers below 128 rows per SM. Right after
~30 ms of GEMMs, which puts the GPU at its power cap as in a step, one call
now takes 16.7 us for pre_expert_norm at 4k rows (18.4 with the weight read
one vector at a time and no cap), 45.0 at 16k (47.1); norm 28.7 (30.7) and
90.1 (94.2); attention_norm 43.0 and 155.7, as before.

In Muse Spark 816B-A42B, its Dist-MoE SPMD 512 and its LoRA CP16 128k configs
the op takes 28.2, 40.7 and 50.1 ms per step, native's 28.2, 40.7 and 48.9.
There attention_norm's calls overlap FSDP's copies differently: native's
two weight kernels delay its norm by about 2 us, the copies (on their
high-priority stream) start first and mostly finish before it, while here
they start about 10 us into the kernel and count in its time. Per call, the
norm and those copies finish sooner here: 94.6 against 95.8 us (LoRA CP16
128k), 104.0 against 107.2 (SPMD 512), 50.2 against 52.7 (816B-A42B).

### Each kernel alone

`python benchmarks/bench.py muse_spark_rmsnorm` on GB300, microseconds at 16k
tokens:

| Use | x, weight | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| tok_embeddings.norm | bf16 [T, 8192], none | 82.7 / 133.9 | 83.0 / 119.5 | 83.2 / 121.6 |
| attention_norm/ffn_norm | fp32 [T, 8192], bf16 | 162.2 / 247.5 | 162.6 / 299.1 | 159.0 / 243.2 |
| post_attention_norm | bf16 [T, 8192], none | 82.9 / 133.7 | 82.7 / 119.5 | 83.3 / 121.6 |
| pre_expert_norm | bf16 [T, 4096], bf16 | 48.5 / 101.3 | 45.8 / 93.4 | 46.8 / 82.7 |
| norm | bf16 [T, 8192], bf16 | 86.4 / 135.3 | 84.2 / 170.7 | 84.3 / 132.7 |

Over every use at 4k, 16k and 64k tokens (15 cases):
- forward: 0.994x to 1.110x native's speed (geomean 1.026x), and 1.008x
  `torch.compile`'s time (geomean; 0.941x to 1.087x, worst for
  pre_expert_norm at 4k tokens);
- backward: 1.003x to 1.243x native's speed (geomean 1.091x), and 0.908x
  `torch.compile`'s time (geomean; 0.777x to 1.057x, worst for the norms
  without a weight at 4k tokens).

Kernels this short move by up to 2 us between runs in `bench.py`'s time
(pre_expert_norm's forward at 4k tokens: 17.4 to 19.2 us). By the kernels'
device time (CUPTI), with L2 flushed, the weighted forwards take 0.92x to
0.97x the time they took with the weight read one vector at a time at 4k
tokens and 0.99x at 16k (attention_norm 41.1 against 42.6 us,
pre_expert_norm 12.9 against 13.5, norm 22.7 against 24.7 at 4k), and the
same at 64k (fp32's 0.997x; bf16 takes the same launch there).

The RL generator's forward (`--regime rl`, under inference mode, 16 to 8192
tokens, 30 cases), by the kernels' device time (`fwd_kernel_us`, CUPTI):
1.006x to 1.756x native's speed (geomean 1.211x), and 0.912x
`torch.compile`'s time (geomean; 0.303x to 1.133x, worst for pre_expert_norm
at 64 tokens: 2.81 against 2.48 us). The weighted uses take 0.65x to 1.00x
(geomean 0.83x) the time of the forward that read the weight one vector at
a time: 2.62 against 4.07 us for pre_expert_norm at 16 tokens, 7.62 against
10.30 us for norm at 1k, 12.79 against 14.50 us for attention_norm at 1k.
`bench.py`'s `fwd_us`, which adds the graph launch, moves in steps of about
2 us below 1k tokens.

Native's forward already reaches 88% to 90% of the bench's DRAM roofline at
64k tokens, so these kernels tie it there. Alone, the fp32 forward's shape
picked for the training step streams a little slower at many rows than four
groups of warps with 36 registers per thread (three 512-thread rows per SM,
86% and 90% of the roofline at 16k and 64k tokens): 1.3% to 1.4% there; from
1.5k to 8k rows, the rows per rank of the models, they tie, and below 10
rows per SM, where it was up to 2 us slower, the forward takes the few-rows
shape above. attention_norm's backward at 4k tokens, which has run under
native's speed (0.975x to 0.986x in some runs, 1.003x above), runs native's
persistent grid with one 512-thread program per SM; its launch shape was the
fastest of those tried (one or two groups of warps, the next row in
registers or prefetched into L2, one or two rows ahead).

`torch.compile` doesn't add in native's order, and is faster in a few cases.
The forward takes up to 1.09x its time at 4k to 64k tokens (pre_expert_norm
at 4k, 1.02x at 16k and 64k), and at the RL generator's token counts up to
1.13x (pre_expert_norm at 16 to 256 tokens and norm at 256 to 8192 tokens:
0.2 to 0.9 us; the norms without a weight up to 1.06x, 0.1 to 0.4 us). The
backward takes 1.06x its time for the norms without a weight at 4k tokens
(1.02x at 16k). Native's order makes each lane's sum a sequential chain of
fmas (64 per lane in pre_expert_norm's forward) where `torch.compile` sums a
tree, which is the likely cost at 4k tokens, where the kernels don't fill
the GPU. The weighted backward takes native's persistent grid (304 programs
on GB300), which the weight gradient's order fixes; each program walks its
rows one at a time. `torch.compile`'s backward for attention_norm/ffn_norm
and norm at 64k tokens takes 1078 us and 591 us.
