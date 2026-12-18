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
  native's autograd forms. Two more kernels sum that product over rows in
  the order of native's `sum_to_size(weight)`, ATen's column sum, from
  `kernels/triton/column_sum_order.py`: fp32 partials per CTA of ATen's
  grid, and a final combine that casts to bf16 once. A `[T, D]` past 2^31
  bytes is summed in ATen's row pieces, added in fp32.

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

`tests/test_muse_spark_input_scaled_rmsnorm.py` checks each claim at the test
cases and every use at 4096 tokens.

## Performance

`python benchmarks/bench.py muse_spark_input_scaled_rmsnorm` on GB300,
microseconds at 16k rows:

| Use | D | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| post_ffn_norm | 8192 | 365.0 / 593.5 | 84.2 / 254.6 | 83.4 / 270.1 | 81.0 / 216.2 |
| routed_experts.output_postprocess | 4096 | 181.8 / 339.0 | 46.2 / 135.6 | 46.2 / 132.6 | 42.1 / 113.8 |

Over both uses at 4k to 256k rows:
- forward: 3.1x to 4.7x native's speed (geomean 4.23x), and 0.96x
  `torch.compile`'s time (geomean; 0.88x to 1.01x). At D = 4096 from 64k
  rows both run at about 90% of the DRAM roofline, a tie within 1%;
- backward: 2.6x to 3.1x native's speed (geomean 2.87x), and 0.87x
  `torch.compile`'s time (geomean; 0.83x to 0.96x).
