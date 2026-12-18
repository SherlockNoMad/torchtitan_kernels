# kernels/triton/muse_spark_residual

The `triton` backend of
[`interfaces.muse_spark_residual`](../../../interfaces/muse_spark_residual.py):
hand-written Triton kernels (`kernels.py`) for Muse Spark's norm-preserving
residual, `alpha_1D * stream_TD + beta_1D * branch_TD`, run as custom ops by a
`TritonOp` (`__init__.py`).

Native computes the gate's coefficients with fp32 ATen ops on `[1, D]`, then
the blend with one `[T, D]` kernel per op. Its backward writes the stream's
and the branch's gradients, sums the fp32 products `grad * stream` and
`grad * branch` over T for `alpha` and `beta` (the muls' `sum_to_size`, ATen's
reduction over dim 0), and runs the coefficients' chain back to the gate.
These kernels:

- Forward: one pass. Each program computes the coefficients of its columns
  and writes the blend. Nothing is saved besides the inputs; the backward
  recomputes the coefficients.
- Backward: one pass that visits the rows in the order of ATen's column sum,
  writes both input gradients for them and sums both products. Then the
  shared column-sum module's final kernel combines the CTAs' sums, and a
  small kernel runs the chain to the gate's gradient. The products are never
  stored.

Every op rounds as native's does: no fma contraction, `sqrt.rn`, `div.rn`,
libdevice's `expf`, and the division by `temperature` as a multiply by its
fp32 reciprocal, as ATen divides by a scalar. The chain follows eager
autograd's formulas op by op. The column sums follow ATen's order from the
shared `kernels/triton/column_sum_order.py` (its docstring spells it out),
which depends on T and the SM count.

## Inputs

Contiguous fp32 `stream_TD` and bf16 `branch_TD` `[T, D]` (any T >= 1) and a
bf16 `gate_D` `[D]`, with D a multiple of 4. `temperature` and `eps` are
runtime arguments. `kernels.covers` checks these; the interface runs native on
other inputs (no model's): native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's column-sum order for the gate's gradient |
| Batch invariant | yes | the output and the input gradients are per element; only the gate's gradient sums over tokens, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The column sums' order belongs to ATen's reduction and the SM
count. Other torch builds or GPUs can change it. Nothing checks the target at
run time.

Verified bitwise against native on that target:
- forward and backward at the model's D = 8192 (`temperature=0.3`,
  `eps=1e-3`), at T in {1, 2, 3, 17, 129, 256, 4096, 16384, 65536}, 10 seeds
  each, with normal, wide-range, zero and -0 inputs, and at T in
  {131072, 262144}, where ATen splits the rows for 32-bit indexing;
- D in {4, 128, 1024, 2048, 2880, 10240} at T in {1, 2, 17, 4096}, 4 seeds
  each, and other `temperature` and `eps` at D = 8192;
- every finite bf16 gate value (D = 65280 columns) at T in {1, 3, 300}, with
  `temperature` and `eps` of (0.3, 1e-3), (1.0, 1e-3), (0.7, 1e-2), (0.3, 0),
  (1.0, 0) and (0.3, 1e-45): with `eps = 0`, large gates make
  `alpha ** 2 == eps`, where the clamp passes no gradient.

`tests/test_muse_spark_residual.py` checks each claim at the test cases and
every use at 4096 tokens.

## Performance

`python benchmarks/bench.py muse_spark_residual` on GB300, microseconds at 16k
tokens:

| Model | D | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Muse Spark 816B-A42B | 8192 | 1004.3 / 1430.5 | 193.1 / 411.2 | 193.5 / 411.4 | 195.4 / 337.6 |

At 4k to 256k tokens:
- forward: 4.8x to 5.3x native's speed (geomean 5.12x), and 1.01x
  `torch.compile`'s time (geomean, up to 1.01x);
- backward: 4.2x to 4.3x native's speed (geomean 4.23x), and 0.81x
  `torch.compile`'s time (geomean, up to 0.83x).
