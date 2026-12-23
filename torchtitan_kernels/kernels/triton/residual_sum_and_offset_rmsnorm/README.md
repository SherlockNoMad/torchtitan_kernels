# kernels/triton/residual_sum_and_offset_rmsnorm

The `triton` backend of
[`interfaces.residual_sum_and_offset_rmsnorm`](../../../interfaces/residual_sum_and_offset_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for Qwen3.5's residual sum and
offset RMSNorm, `h = residual + delta` and
`(1 + weight) * h * rsqrt(mean(h^2, -1) + eps)`, run as custom ops by a
`TritonOp` (`__init__.py`).

Native runs each op as its own ATen kernel, in fp32 after the bf16 sum. Its two
reductions over D (the mean square, and the backward's sum for the rsqrt's
gradient) are ATen's row reductions. Its weight gradient sums the fp32
product `grad * x_normed` over T with ATen's column reduction, then casts it
to bf16. These kernels hold each row in registers:

- Forward: one pass per row writes `h`, the output and each row's `rstd`.
  The custom op saves `h`, `rstd` and the weight for the backward. Each
  thread holds the columns of its lane of ATen's row order and adds their
  squares chunk by chunk with an in-thread `tl.cumsum`. A long row's chunks
  split over warps (at most 24 each), each warp's sums continuing from the
  previous warp's.
- Forward, few rows (at most 256: an RL generator's decode and prefill): the
  weight loads with the row, before the reduction, so its latency is off
  the path from the reduction to the output. From D = 1024 with 32 lanes per
  row (every model but D = 8192) a Gluon kernel (`_forward_row_kernel`)
  takes them: one row per program over 8 warps (4 above 64 rows) loads
  `residual`, `delta` and the weight in 16-byte vectors, stores `h`, puts
  the squares in shared memory and reads them back as one (lane,
  accumulator) chain per thread, added in order with an in-thread cumsum;
  the chains' ends go through shared memory once more for the lane sums
  and the halving tree, and the output is written from registers.
- Backward, one pass (many tokens: at least one accumulator of ATen's column
  reduction per SM, with 4 rows each or more): one program per accumulator
  (CTA, warp, accumulator) visits that accumulator's rows in its order,
  writes their input gradients, and keeps the running sum of the weight's
  product over its rows. At D = 5120 and 8192 the program holds each row in
  the forward's layout, so the rsqrt's gradient adds in-thread chains
  instead of rereading the row, and loads its accumulator's next row before
  this row's work. At other D, L2 prefetches the program's next row
  (`cp.async.bulk.prefetch`, no registers) while it works on this one, and
  at D = 1024, 2560, 3072 and 4096 the reduction's chunks load at fixed
  offsets from per-row pointers (with `grad_h` loaded after the reduction,
  and at most 128 registers, where faster). A small kernel reduces each
  CTA's accumulators, and a last one adds the CTAs in the shared column-sum
  module's order (`combine_partials`) and stores the bf16 weight gradient;
  both are programmatic dependent launches that wait on the kernel before
  (`gdc_wait`), so their launches overlap its end.
- Backward, two passes (fewer tokens): one program per row writes the input
  gradients, then a kernel recomputes the products in the column reduction's
  order, and the last kernel above adds the CTAs.

The row reductions follow `kernels/triton/row_sum_order.py` (32 or 512
lanes per row, 4 accumulators per lane, then the lane trees). The forward
(and the backward at D = 5120 and 8192) relies on Triton 3.9 running
`tl.cumsum` sequentially within a thread, which the bitwise tests guard; the
backward at other D rereads each chunk of the row from cache in ATen's
order. The column sum follows
`kernels/triton/column_sum_order.py`. Every op rounds as native's does (no
fma contraction, libdevice's `rsqrt` compiled without flushing denormals, the
mean's factor and `1 / D` as ATen computes them): with `eps = 0` a row below
about 1e-19 has a denormal mean, whose rsqrt native keeps finite. The launch
shapes never change the bits.

## Inputs

Contiguous bf16 `residual_TD` and `delta_TD` `[T, D]` with T >= 16, and a
bf16 `weight_D` `[D]`, with D a multiple of 4 from 128 to 16384. `eps` is a
runtime argument. `kernels.covers` checks these; the interface runs native
on other inputs: native is bitwise with itself. Below 16 rows ATen gives each
row more lanes, another order.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, ATen's row order for the reductions over D, and ATen's column order for the weight gradient |
| Batch invariant | no | native isn't: ATen's row order changes below 16 rows, where the interface runs native |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. Both orders belong to ATen's reduction, and the column sum's to
the SM count too. Other torch builds or GPUs can change them. Nothing checks
the target at run time.

Verified bitwise against native on that target (`h`, the output and all
three gradients), with normal random inputs and `eps=1e-6`:
- every model's D (1024, 2048, 2560, 3072, 4096, 5120, 8192) at T in {16,
  17, 63, 64, 100, 129, 256, 1000, 1023, 1024, 1025, 2048, 4096, 8192, 16384,
  65536}, 2 seeds each, both backward paths: 224 runs;
- every model's D at T = 262144, where the weight gradient's rows split for
  32-bit indexing (up to 4 pieces at D = 8192);
- D in {128, 136, 1028, 6144, 7168, 8160, 8164, 12288, 16384} at T in {16,
  129, 1025, 4096, 16384}: the range's ends, and 32 vs 512 lanes per row
  (8160 vs 8164).

`tests/test_residual_sum_and_offset_rmsnorm.py` checks each claim at the
test cases (the two-pass backward), every model at 4096 tokens (the one-pass
backward), the two-pass backward with several CTAs, and the one-pass
backward on rows the L2 prefetch skips (D = 1028, an unaligned output
gradient), and the few-rows forward on both sides of its bounds (16, 65,
256 and 257 rows) at every model's D, D = 128, 1028, 8160 and 16384.

## Performance

`python benchmarks/bench.py residual_sum_and_offset_rmsnorm --tokens 4096
16384 65536` on GB300, microseconds at 64k tokens:

| Models | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.5 0.8B | 1024 | 649.3 / 1317.0 | 84.7 / 112.9 | 83.4 / 101.6 |
| Qwen3.5 2B (+2) | 2048 | 1254.3 / 2706.3 | 159.2 / 185.8 | 159.5 / 175.7 |
| Qwen3.5 4B | 2560 | 1557.5 / 3355.2 | 197.8 / 274.8 | 197.3 / 240.3 |
| Qwen3.5 9B (+1) | 4096 | 2456.5 / 5295.2 | 312.1 / 346.8 | 309.4 / 346.8 |
| Qwen3.5 27B (+2) | 5120 | 3056.5 / 6584.2 | 386.0 / 533.3 | 382.4 / 619.5 |
| Qwen3.5 122B-A10B | 3072 | 1858.1 / 3727.0 | 234.2 / 290.0 | 235.5 / 269.4 |
| Qwen3.8 2.4T-A95B | 8192 | 4949.9 / 10575.6 | 610.6 / 703.4 | 608.0 / 694.0 |

Over every model at 4k to 64k tokens:
- forward: 4.1x to 8.1x native's speed (geomean 6.91x), and 1.00x
  `torch.compile`'s time (geomean; up to 1.02x);
- backward: 5.4x to 15.4x native's speed (geomean 10.38x), and 0.95x
  `torch.compile`'s time (geomean; up to 1.16x, at D = 5120; 1.10x at
  D = 4096 and 4k tokens, where 1024 accumulators of 4 rows each make two
  waves of programs).

The RL generator's forward (`--regime rl`, inference mode), the kernels'
CUPTI device time (`fwd_kernel_us`) in microseconds on GB300, before the
few-rows forward / now / `torch.compile`:

| Models | D | 16 tokens | 64 tokens | 256 tokens |
|---|---|---|---|---|
| Qwen3.5 0.8B | 1024 | 2.83 / 2.02 / 2.41 | 2.72 / 2.11 / 2.35 | 2.87 / 2.42 / 2.58 |
| Qwen3.5 2B (+2) | 2048 | 2.98 / 2.19 / 19.35 | 3.19 / 2.37 / 2.50 | 3.50 / 2.83 / 2.81 |
| Qwen3.5 4B | 2560 | 3.26 / 2.32 / 2.44 | 3.27 / 2.50 / 2.56 | 3.71 / 3.13 / 3.19 |
| Qwen3.5 9B, 397B-A17B | 4096 | 3.11 / 2.51 / 5.21 | 3.27 / 2.69 / 2.80 | 4.00 / 3.79 / 3.75 |
| Qwen3.5 27B (+2) | 5120 | 3.72 / 2.68 / 3.58 | 3.97 / 2.87 / 3.81 | 4.72 / 4.28 / 4.72 |
| Qwen3.5 122B-A10B | 3072 | 3.90 / 2.33 / 2.46 | 4.03 / 2.51 / 2.54 | 4.56 / 3.35 / 3.36 |
| Qwen3.8 2.4T-A95B | 8192 | 3.54 / 2.99 / 4.07 | 3.80 / 3.29 / 4.35 | 5.19 / 5.12 / 5.56 |

(`torch.compile`'s 19.35 and 5.21 us at 16 tokens are a single compile's
outliers.) From 257 tokens the forward is the kernel above, unchanged (the
same PTX at every model's D).

The one-pass backward reads the output gradient, `grad_h` and `h` once from
DRAM and writes the input gradient once, the least its saved tensors allow;
with the L2 prefetch it runs at about 80% of the DRAM roofline at D = 4096
and 64k tokens (a plain 3-read, 1-write elementwise kernel reaches 89%). The
weight gradient's small kernels add 6 to 9 us.
