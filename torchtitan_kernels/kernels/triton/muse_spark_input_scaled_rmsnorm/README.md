# kernels/triton/muse_spark_input_scaled_rmsnorm

The `triton` backend of
[`interfaces.muse_spark_input_scaled_rmsnorm`](../../../interfaces/muse_spark_input_scaled_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for `rms_norm((weight + gain_center)
* x)`, run as custom ops by a `TritonOp` (`__init__.py`).

Native runs the gain-centered scale as two bf16 elementwise kernels, then
torch's fused RMSNorm without a weight: on sm_90 and newer, `torch._native`'s
CuTe-DSL kernel. Its backward runs that kernel's input gradient, multiplies by
`weight + gain_center`, and sums the bf16 product `grad_scaled * x` over rows
for the weight. These kernels do it in one pass per direction:

- Forward: one program per row (or a few rows). It scales the row in bf16 as
  native's two kernels round, sums its squares, and writes `out` and the
  per-row `rstd`, which the custom op saves with `x` and `weight` for the
  backward.
- Backward: per row, `grad_x` and the bf16 product `grad_scaled * x` that
  native's autograd forms, summed over rows in the order of native's
  `sum_to_size(weight)`, ATen's column sum, from
  `kernels/triton/column_sum_order.py`. That sum is `P = 4 * stride`
  sequential fp32 sums ("chains"), chain c over rows c, c + P, c + 2P, ..
  One program per chain takes its rows in that order and adds each row's
  product into fp32 sums in registers, so the product never goes to memory.
  While it works on a row, it prefetches the chain's next row into L2. Two
  small kernels then add each CTA's chains and the CTAs as ATen does, and
  cast to bf16 once. Below 1024 rows (at both uses' D), ATen's sum runs one
  CTA per column block, and its 16 chains are too few programs: there one
  program per row writes the product, and the first small kernel adds the
  rows in ATen's order. A `[T, D]` past 2^31 bytes is summed in ATen's row
  pieces, added in fp32. Before them, a tiny kernel rounds
  `weight + gain_center` to bf16 once for the rows to load. The kernels
  after it start as programmatic dependent launches; each waits for the
  previous kernel to finish before it reads anything.

The norm adds in the CuTe-DSL kernel's order, which the fused-norm kernels
share from `kernels/triton/rmsnorm_order.py` (its docstring spells it out):
- Each row is split into 16-byte vectors, with the kernel's lanes per row.
- Each lane runs a sequential fp32 fma chain over its vectors.
- The lanes combine by halving trees.
- `rstd = rsqrt.approx.ftz(div.rn(sum, D) + eps)`, and the input gradient's
  multiply is folded into the subtraction.

The launch shape (rows per program, warps) never changes the bits.

## Inputs

Contiguous bf16 `x_TD` `[T, D]` (any T) and `weight_D` `[D]`, with D a
multiple of 8 up to 16384, and `x_TD` 16-byte aligned (native's RMSNorm takes
another path otherwise). T = 0 happens in `routed_experts.output_postprocess`
when a rank's routed experts receive no tokens: the outputs are empty and the
weight gradient, a sum over no rows, is +0, as native's. `gain_center` and
`eps` are runtime arguments. `kernels.covers` checks these; the interface runs native on other inputs,
which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's elementwise kernels, its fused RMSNorm, and ATen's column sum for the weight gradient |
| Batch invariant | yes | each row is computed alone; only the weight gradient sums over rows, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132, nvidia-cutlass-dsl
4.8.1 and Triton 3.9.0. Native's order belongs to torch's fused RMSNorm and
the compiler it is built with. Other torch builds, cutlass-dsl versions or
GPUs can change it (on H100, D = 8192 differs). Nothing checks the target at
run time.

Verified bitwise against native on that target:
- forward and backward at both uses' D (4096, 8192; `gain_center=1.0`,
  `eps=1e-8`), at T in {1, 2, 17, 129, 256, 4096, 65536}, 14 seeds each,
  including extreme values, and at T = 0;
- D in {64, 128, 1024, 2880, 3584, 16384}, with other `gain_center` and `eps`,
  at T in {1, 17, 4096}, 4 seeds each;
- the weight gradient's column sum against ATen's `sum_to_size` of the same
  bf16 product: D in {4096, 8192} at 36 T from 1 to 131072, and past 2^31
  bytes (T = 262144 and 300001 at D = 8192, 600000 at D = 4096, two or
  more row pieces).

The backward's chain kernel, against native (output and both gradients):
- D in {4096, 8192} at T in {0, 1, 2, 17, 63, 64, 129, 256, 512, 1000, 1023,
  1024, 2048, 4096, 6144, 9999, 16384, 32768, 49152, 65536}, 2 to 4 seeds
  each, with and without extreme values;
- D in {8, 64, 128, 1024, 2880, 3584, 16384}, with other `gain_center` and
  `eps`, at T in {1, 17, 4096, 20000}, 2 seeds each;
- D in {4096, 8192} at 21 T from 3 to 131072 around the changes of ATen's
  configuration, and past 2^31 bytes (T = 131073, 196608, 262144 and 300001
  at D = 8192, 262145 and 600000 at D = 4096);
- against eager, forward and backward captured in a CUDA graph and replayed
  with other inputs, and back-to-back calls with alternating inputs: D in
  {4096, 8192} at 7 T each from 1 to 140000.

`tests/test_muse_spark_input_scaled_rmsnorm.py` checks each claim at the test
cases and every use at 4096 tokens.

## Performance

`python benchmarks/bench.py muse_spark_input_scaled_rmsnorm` on GB300,
microseconds at 16k rows:

| Use | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| post_ffn_norm | 8192 | 365.6 / 595.8 | 84.4 / 254.7 | 83.1 / 138.0 |
| routed_experts.output_postprocess | 4096 | 188.4 / 339.5 | 45.8 / 134.6 | 45.8 / 81.6 |

Over both uses at 4k to 256k rows:
- forward: 3.1x to 4.7x native's speed (geomean 4.20x), and 0.97x
  `torch.compile`'s time (geomean; 0.89x to 1.01x). At D = 4096 from 64k
  rows both run at about 90% of the DRAM roofline, a tie within 1%;
- backward: 2.7x to 5.0x native's speed (geomean 4.07x), and 0.61x
  `torch.compile`'s time (geomean; 0.52x to 0.90x). It reaches 74% of the
  DRAM roofline at D = 8192 from 16k rows and 81% at D = 4096 from 64k,
  84% at both at 256k. The earlier backward, which wrote the product and
  read it back for the weight gradient, moved 10 bytes per element instead
  of 6 and reached 47% to 53% there.
