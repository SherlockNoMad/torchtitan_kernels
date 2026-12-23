# kernels/triton/offset_rmsnorm

The `triton` backend of
[`interfaces.offset_rmsnorm`](../../../interfaces/offset_rmsnorm.py):
hand-written Triton kernels (`kernels.py`; the wider backwards in Gluon,
Triton's explicit-layout dialect, for their shared memory) for Qwen3.5's
OffsetRMSNorm, `(1 + weight_D) * x_TD * rsqrt(mean(x_TD^2, -1) + eps)`, run
as custom ops by a `TritonOp` (`__init__.py`).

Native runs one ATen kernel per op in fp32: the cast, `x * x`, the mean over
D (ATen's row sum times its mean factor), `+ eps`, `rsqrt`, the two muls and
the cast back. Its backward runs each op's backward formula: the sum over D of
`grad * x` for rstd (the mul's `sum_to_size`), rsqrt's and the mean's
formulas, the pow's and the mul's input gradients added, and the sum over the
rows of `grad * x_hat` for the weight. These kernels:

- Forward: it adds each row's squares in the order of ATen's row sum, keeps
  the row's rstd for the backward, then writes the output. A call autograd
  doesn't record (an RL generator's, under inference mode) doesn't write
  the rstd. At D = 128 and 256 a program takes a block of rows and keeps
  them in registers between the two (one read of `x`): up to 131072 rows, 4
  rows per program (8 from 4097 rows) as 16-byte vectors, a thread holding
  two lanes' columns of each 128-column chunk, so the sums over the chunks
  and each lane's 4 columns are in-thread and the lanes' halving tree is two
  butterflies over 16 threads (even lanes and odd lanes) and an add; `x`
  and the weight are loaded at once. Above, 16 rows per program in ATen's
  lanes. Wider rows, few of them (up to 1024 at the model dims, 2048 at D =
  2048 and 2560, 8192 at D = 1024: an RL generator's decode and prefills):
  one program per row loads `x` and the weight at once and writes the output
  from its registers. Its squares go through shared memory as in the
  backward (up to 512 rows), or each thread holds its lane's columns (at D =
  1024 from 1025 to 4096 rows, two rows per warp in the layout of D = 256).
  With more rows a program per block of rows reads each row again from
  cache.
- Backward at D = 128 and 256: one pass in the order of ATen's column sum.
  Each program is one of ATen's CTAs and owns whole rows: per step it takes
  the rows of its four accumulators, adds each row's `fl(dy * (1 + w)) * x`
  in the order of ATen's row sum, then writes the input gradients and adds
  the weight's products. `x` and the output gradient are read once from
  DRAM.
- Backward at other D: one pass. ATen's sum over rows for the weight is
  `4 * stride` sequential fp32 sums ("chains"): accumulator i of warp y of
  CTA z adds rows `z * height + y + i * stride + 4 * stride * j` in order.
  A program runs the 4 chains of one CTA warp in turn (one chain where more
  programs finish sooner), with the next row's loads in flight and the row
  after that prefetched into L2. Per row it writes the input gradient and
  adds the weight's products into the chain's sums in registers, and it
  folds its 4 chains in shared memory as ATen folds a warp's accumulators.
  From D = 1024 to 8160 (32 lanes per row) a row is held as 16-byte vectors:
  its `fl(dy * (1 + w)) * x` go to shared memory and come back as one lane
  accumulator per thread, so each accumulator's sum over the row is
  in-thread, then lane_chain and the lanes' halving tree (a warp's
  butterfly); two barriers per row. Below D = 1024 (one warp per row) and
  above 8160 (512 lanes, 16 warps) each thread holds its lane's columns, so
  the sums are in-thread without shared memory.
- The weight's sums end with one small kernel after 4 chains per program
  (each CTA's warp tree, then the CTAs in the column-sum module's order),
  or with a fold kernel and the column-sum module's last step (the same
  order, its chains over the CTAs software-pipelined) after one. At D = 128
  and 256 the last step follows the fused pass. The products are never
  stored; each chain's (or CTA warp's) sum is.

On the host the forward works out its launch once per shape and strides of
`x` (the kernel, its launch shape and layouts, the mean factor) and keeps
it. After the first call for a shape it launches the kernel as Triton
compiled it, not through `JITFunction`, which specializes every argument
again on each call; it still does with a launch hook set (a profiler's) or
an `x` or weight that isn't 16-byte aligned. Without autograd it allocates
no rstd for the block kernels and returns none. At an RL generator's token
counts (`bench.py --regime rl`) a call takes 22 to 38 us of host time
(`host_fwd_us`), 0.34x to 0.64x of the `JITFunction` launch's (46 to 74 us).

Every op rounds as native's does: no fma contraction, libdevice's `rsqrt` (as
ATen's, compiled without flushing denormals: with `eps = 0` a row below about
1e-19 has a denormal mean, whose rsqrt native keeps finite), the mean as a multiply by ATen's fp32 mean factor and the mean's
backward by `fl(1 / D)` (ATen divides by a scalar with its reciprocal). The
row sums follow ATen's order from the shared `kernels/triton/row_sum_order.py`
(32 lanes per row, or 512 for D > 8160, 4 accumulators per lane, halving
trees), the weight's sum from `kernels/triton/column_sum_order.py`, which
depends on the row count and the SM count. Their docstrings spell the orders
out.

## Inputs

A bf16 `x_TD` `[T, D]` or `[T, H, D]` with unit stride over D, contiguous or
not dense (the models hand over the query half of `[T, H, 2D]` and the query
columns of the indexer's projection): native's fp32 copy of such an `x` is
contiguous. At least 16 rows (T, or T * H), and D a multiple of 4 from 128 to
16384 (every model's D is one): the rows `row_sum_order` models. A
contiguous bf16 or fp32 `weight_D` `[D]`; any `eps`. `kernels.covers` checks these; the interface runs
native on other inputs: native is bitwise with itself. Below 16 rows ATen
gives each row more lanes, in another order.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's row-sum and column-sum orders |
| Batch invariant | no | as native: the weight's gradient sums over rows in an order that changes with the row count, and so do native's row sums below 16 rows (run native) |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The sums' orders belong to ATen's reduction (the column sum's
also to the SM count). Other torch builds or GPUs can change them. Nothing
checks the target at run time.

Verified bitwise (byte for byte) against native on that target, forward,
input gradient and weight gradient, through the interface:
- on each of the 19 distinct layouts of the 52 model uses (flat D in
  {128, 1024, 2048, 2560, 3072, 4096, 5120, 8192}; contiguous heads, H in
  {1, 2, 4, 16} at D = 256; query halves of `[T, H, 512]`, H in
  {6, 8, 16, 24, 32, 64}; the indexer's query columns, H = 4 at D = 128), at
  T in {1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129,
  255, 256, 257, 384, 511, 512, 513, 1000, 1023, 1024, 1025, 2048, 2049,
  4096, 4097, 8191, 8192, 8193, 16384, 32771}, 2 seeds
  each (T and T * H below 16 run native);
- on the same layouts at T in {65536, 100003, 131075, 262144}, where ATen
  splits the weight's sum over rows for 32-bit indexing;
- at D in {64, 128, 132, 256, 512, 1000, 1024, 2048, 2052, 2560, 3072, 4096,
  4100, 5120, 8160, 8192, 8196, 12288, 16384, 16388} and T in {16, 17, 129,
  300, 513, 1000, 4096, 20001, 70001}, flat, as `[T, 3, D + 4][..., :D]` and
  as unevenly spaced heads (`[T, 4 D + 64][:, :3 D]`), each also with zero
  rows, -0 output gradients and negative weights (D = 64 and 16388 run
  native);
- on the layouts at D = 128 and 256 at the T on both sides of 4096 and
  131072 rows (T * H), 2 seeds each.

Each case also checks the forward under inference mode (no rstd written)
against native's. `tests/test_offset_rmsnorm.py` checks each claim at the
test cases.

## Performance

`python benchmarks/bench.py offset_rmsnorm` on GB300 (every model use, 52
per token count), microseconds at 16k tokens for one use of each dims:

| Use | dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.5 0.8B attention_norm/ffn_norm/norm | D = 1024 | 155.4 / 345.7 | 16.9 / 37.0 | 17.5 / 33.3 |
| Qwen3.5 2B attention_norm/ffn_norm/norm | D = 2048 | 311.8 / 653.3 | 26.6 / 55.4 | 27.1 / 45.9 |
| Qwen3.5 4B attention_norm/ffn_norm/norm | D = 2560 | 383.7 / 801.3 | 35.3 / 80.3 | 36.1 / 53.8 |
| Qwen3.5 122B-A10B attention_norm/ffn_norm/norm | D = 3072 | 455.2 / 947.7 | 39.1 / 83.7 | 37.1 / 59.9 |
| Qwen3.5 397B-A17B attention_norm/ffn_norm/norm | D = 4096 | 593.9 / 1241.5 | 45.8 / 94.4 | 45.8 / 76.1 |
| Qwen3.5 27B attention_norm/ffn_norm/norm | D = 5120 | 734.2 / 1530.1 | 55.5 / 138.8 | 59.7 / 98.8 |
| Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm | D = 8192 | 1171.5 / 2617.8 | 84.1 / 169.0 | 84.1 / 139.4 |
| Qwen3.6 27B (TP4) k_norm | H = 1, D = 256 | 50.0 / 112.8 | 9.1 / 21.0 | 8.7 / 16.9 |
| Qwen3.5 27B k_norm | H = 4, D = 256 | 160.5 / 397.4 | 16.9 / 36.8 | 16.9 / 35.4 |
| Qwen3.5 35B-A3B q_norm | H = 16, D = 256 | 717.1 / 1369.0 | 45.6 / 90.4 | 45.8 / 78.4 |
| Qwen3.8 2.4T-A95B q_norm | H = 64, D = 256 | 2774.2 / 5363.0 | 158.2 / 281.3 | 157.8 / 248.0 |
| Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm | D = 128 | 35.4 / 86.7 | 8.7 / 18.9 | 8.7 / 12.9 |
| Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm | H = 4, D = 128 | 94.7 / 239.0 | 12.8 / 29.6 | 12.8 / 21.7 |

Speedup over native = native time / triton time; time relative to
`torch.compile` = triton time / torch.compile time. Geomean over the 52 uses
(range):

| tokens | fwd vs native | bwd vs native | fwd vs compile | bwd vs compile |
|---|---|---|---|---|
| 4096 | 6.74x (3.52x to 15.61x) | 8.14x (4.61x to 17.38x) | 0.96x (up to 1.25x) | 0.78x (up to 1.00x) |
| 16384 | 10.17x (4.06x to 17.58x) | 12.61x (6.66x to 21.62x) | 1.00x (up to 1.09x) | 0.79x (up to 1.01x) |
| 65536 | 13.75x (6.44x to 18.25x) | 17.61x (10.30x to 22.31x) | 1.01x (up to 1.11x) | 0.86x (up to 0.97x) |
| 262144 | 15.58x (11.80x to 18.46x) | 20.75x (16.38x to 22.52x) | 1.00x (up to 1.06x) | 0.69x (up to 0.99x) |

`torch.compile` isn't bitwise with native. Both backwards read `x` and the
output gradient once and fuse the input gradient with the weight's partial
sums. The flat backward moves its bytes at about 77% to 80% of the DRAM
roofline at 64k tokens (from D = 2048) and 79% to 83% at 256k (an
elementwise kernel reaches 88%). With fewer rows, latency sets its time: a
program holds a row's `x`, output gradient and weight in registers (about
230 per thread at D = 4096, so 2 programs per SM), and each row waits for
its loads, two barriers and the 32-add chains of its sum. At 4096 rows a
chain of ATen's weight sum has only 4 rows (D = 4096), so the start-up
weighs more. The per-head backward at H = 1 and 2 (about 17 and 23 us at 16k
tokens) is short enough for launch and latency to dominate.

The tables above predate the RL forward below. At these token counts it
changed the forward at D = 128 and 256 up to 131072 rows and at D = 1024 to
5120 up to 8192 rows: in alternating runs the training forward (rstd
saved) took 0.97x the previous kernels' time at 4096 tokens (geomean over
the 52 uses), 0.99x at 16384 and 1.00x at 65536; the backward is unchanged.

At an RL generator's token counts (`--regime rl`: the forward alone, under
inference mode), the forward's kernel time (`fwd_kernel_us`, CUPTI) in
microseconds, triton / torch.compile:

| Use | dims | 16 | 64 | 256 | 1024 | 2048 | 8192 |
|---|---|---|---|---|---|---|---|
| Qwen3.5 2B attention_norm/ffn_norm/norm | D = 2048 | 2.2 / 11.2 | 2.3 / 8.2 | 2.6 / 8.7 | 3.7 / 9.1 | 4.9 / 9.6 | 13.2 / 14.4 |
| Qwen3.5 122B-A10B attention_norm/ffn_norm/norm | D = 3072 | 2.3 / 11.8 | 2.3 / 2.4 | 2.8 / 2.8 | 4.5 / 4.5 | 6.6 / 7.2 | 18.3 / 20.1 |
| Qwen3.5 397B-A17B attention_norm/ffn_norm/norm | D = 4096 | 2.4 / 19.1 | 2.5 / 2.5 | 3.1 / 16.5 | 5.5 / 5.1 | 8.0 / 8.3 | 23.7 / 23.1 |
| Qwen3.5 27B attention_norm/ffn_norm/norm | D = 5120 | 2.5 / 3.1 | 2.6 / 3.1 | 3.5 / 3.5 | 6.5 / 7.2 | 9.9 / 9.9 | 30.8 / 27.2 |
| Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm | D = 8192 | 2.6 / 3.2 | 2.9 / 3.4 | 3.9 / 4.1 | 7.7 / 7.5 | 13.4 / 13.0 | 41.6 / 43.5 |
| Qwen3.5 397B-A17B q_norm | H = 32, D = 256 | 2.1 / 2.0 | 2.4 / 2.8 | 3.5 / 6.1 | 7.2 / 7.2 | 12.2 / 12.3 | 41.7 / 40.8 |
| Qwen3.5 397B-A17B k_norm | H = 2, D = 256 | 1.8 / 1.9 | 2.0 / 2.0 | 2.1 / 2.1 | 2.4 / 2.8 | 2.7 / 4.1 | 4.5 / 10.4 |
| Qwen3.5 27B k_norm | H = 4, D = 256 | 2.0 / 2.0 | 2.0 / 2.0 | 2.2 / 2.2 | 2.7 / 4.2 | 3.4 / 3.6 | 7.1 / 7.2 |
| Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm | H = 4, D = 128 | 1.9 / 1.9 | 2.0 / 1.9 | 2.1 / 2.1 | 2.4 / 3.7 | 2.8 / 5.8 | 5.1 / 5.1 |

Over the 312 cells (52 uses at 6 token counts) the forward takes 0.96x the
time of the previous kernels (geomean; 0.80x to 1.01x, 0.84x for the query
half of `[T, 32, 512]` at 1024 tokens) and 0.80x torch.compile's. Nine
cells take more than 3% longer than torch.compile: D = 5120 at 8192 tokens
(1.13x), D = 4096 at 1024 (1.06x), D = 8192 at 2048, D = 1024 at 1024 and
24 heads at 8192 tokens (196608 rows, above the block kernel; 1.03x), and
8 query heads at 64 tokens (1.04x, 0.08 us). At flat D, ATen's order keeps
a row's sum in one warp (4 chains per lane over D / 128 chunks), so a row
takes one warp's latency, where torch.compile spreads a row over 8 warps
with a tree. At D = 256 the block kernel runs about as fast as the bytes
move after an L2 flush: a copy of 32768 query halves takes about 6.9 us,
the block kernel and torch.compile 7.1 to 7.3.
