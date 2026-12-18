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

- Forward: one pass per row writes `h`, the output and each row's `rstd`,
  which the custom op saves with the inputs.
- Backward, one pass (many tokens: at least one accumulator of ATen's column
  reduction per SM, with 4 rows each or more): one program per accumulator
  (CTA, warp, accumulator) visits that accumulator's rows in its order,
  writes their input gradients, and keeps the running sum of the weight's
  product over its rows. A small kernel reduces each CTA's accumulators, and
  the shared column-sum module's final kernel adds the CTAs.
- Backward, two passes (fewer tokens): one program per row writes the input
  gradients, then a kernel recomputes the products in the column reduction's
  order.

The row reductions follow `kernels/triton/row_sum_order.py`: each chunk of
the row is reread from cache in ATen's order (32 or 512 lanes per row, 4
accumulators per lane, then the lane trees). The column sum follows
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
backward), and the two-pass backward with several CTAs.

## Performance

`python benchmarks/bench.py residual_sum_and_offset_rmsnorm` on GB300,
microseconds at 64k tokens:

| Models | D | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 1024 | 649.3 / 1314.9 | 83.6 / 109.8 | 83.7 / 112.4 | 83.5 / 106.4 |
| Qwen3.5 2B (+2) | 2048 | 1254.9 / 2706.4 | 159.6 / 184.4 | 160.6 / 188.9 | 158.5 / 197.8 |
| Qwen3.5 4B | 2560 | 1556.6 / 3354.1 | 195.5 / 273.6 | 218.3 / 270.7 | 198.3 / 302.8 |
| Qwen3.5 9B (+1) | 4096 | 2458.2 / 5309.4 | 311.4 / 346.0 | 326.1 / 360.1 | 328.3 / 427.4 |
| Qwen3.5 27B (+2) | 5120 | 3060.5 / 6595.3 | 387.4 / 532.2 | 391.5 / 534.1 | 411.4 / 674.2 |
| Qwen3.5 122B-A10B | 3072 | 1859.6 / 3724.9 | 233.8 / 289.8 | 249.3 / 298.4 | 235.9 / 311.6 |
| Qwen3.8 2.4T-A95B | 8192 | 4958.8 / 10587.2 | 608.5 / 703.3 | 616.8 / 717.6 | 621.8 / 885.0 |

Over every model at 4k to 256k tokens:
- forward: 4.3x to 8.1x native's speed (geomean 6.95x), and 1.03x
  `torch.compile`'s time (geomean, up to 1.10x);
- backward: 4.7x to 16.0x native's speed (geomean 9.68x), and 0.90x
  `torch.compile`'s time (geomean; 1.10x without the two cases where
  `torch.compile` takes 27 and 68 ms, D = 5120 and 8192 at 256k tokens; up to
  1.29x).
