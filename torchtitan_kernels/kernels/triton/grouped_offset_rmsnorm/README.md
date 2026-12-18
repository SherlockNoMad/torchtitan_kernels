# kernels/triton/grouped_offset_rmsnorm

The `triton` backend of
[`interfaces.grouped_offset_rmsnorm`](../../../interfaces/grouped_offset_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for
`rms_norm(x_TSD).flatten(-2) * (1 + weight_C)`, run as custom ops by a
`TritonOp` (`__init__.py`).

Native copies `x_TC` to fp32, runs torch's fused RMSNorm without a weight over
each group of D channels (on sm_90 and newer, `torch._native`'s CuTe-DSL
kernel), multiplies by `1 + weight` and casts back to bf16. Its backward forms
`grad * (1 + weight)`, runs that kernel's input gradient, and sums the fp32
product `grad * normed` over rows for the weight. These kernels fuse the casts
and the elementwise work into the norm:

- Forward: one program per group row (or a few rows), T * S rows of D. It
  sums the row's squares, and writes `out` and the per-row `rstd`, which the
  custom op saves with `x` and `weight` for the backward.
- Backward: per row, `grad_x`. A second pair of kernels sums
  `grad * (x * rstd)` over T for the weight in the order of ATen's column
  reduction, recomputing the product instead of storing it.

The norm adds in the CuTe-DSL kernel's order, which the fused-norm kernels
share from `kernels/triton/rmsnorm_order.py` (its docstring spells it out):
- Each row is split into 16-byte vectors (4 fp32), with the kernel's lanes per
  row.
- Each lane runs a sequential fp32 fma chain over its vectors.
- The lanes combine by halving trees.
- `rstd = rsqrt.approx.ftz(div.rn(sum, D) + eps)`, and the input gradient's
  multiply is folded into the subtraction.

The weight gradient follows ATen's reduction over dim 0 of a contiguous fp32
`[T, C]`: its threads, warps and CTAs per T and SM count, each thread's four
accumulators, and the trees that combine them (`kernels.py`'s docstring
spells it out).

The launch shape (rows per program, warps) never changes the bits.

## Inputs

Contiguous bf16 `x_TC` `[T, C]` (any T >= 1) and `weight_C` `[C]`, with C a
multiple of `group_size` and `group_size` a multiple of 4 below 12288.
`group_size` and `eps` are runtime arguments. `kernels.covers` checks these;
the interface runs native on other inputs (no model's): native is bitwise
with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | the order of native's fused RMSNorm and of ATen's column reduction for the weight gradient |
| Batch invariant | yes | each row is computed alone; only the weight gradient sums over rows, as native's does |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132,
nvidia-cutlass-dsl 4.8.1 and Triton 3.9.0. Native's norm order belongs to
torch's fused RMSNorm and the compiler it is built with, and the weight
gradient's to ATen's reduction and the SM count. Other torch builds,
cutlass-dsl versions or GPUs can change it. Nothing checks the target at run
time.

Verified bitwise against native on that target:
- forward and backward at the uses' dims (S = 4, D in {2048, 2560},
  `eps=1e-6`), at T in {1, 2, 17, 129, 256, 4096, 65536}, 14 seeds each,
  including wide-range, outlier and zero inputs, and at T in {131072, 262144};
- (S, D) in {(1, 64), (2, 128), (8, 1024), (3, 4096), (1, 8192)}, with
  `eps` 1e-6 and 1e-5, at T in {1, 17, 4096}, 4 seeds each;
- D in {4, 8, 16, 32, 36, 100, 2880, 6148, 12284} at T in {1, 17, 4096},
  2 seeds each.

`tests/test_grouped_offset_rmsnorm.py` checks each claim at the test cases and
every use at 4096 tokens.

## Performance

`python benchmarks/bench.py grouped_offset_rmsnorm` on GB300, microseconds at
16k rows (every use, S = 4):

| Model | D | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.8 Flash Next 125B-A6B | 2560 | 920.9 / 1471.8 | 117.1 / 479.8 | 104.9 / 272.5 |
| Qwen4 35B-A3B | 2048 | 738.6 / 1171.4 | 81.7 / 265.0 | 84.2 / 217.7 |

Over both dims at 4k to 256k rows:
- forward: 6.7x to 9.7x native's speed (geomean 8.57x), and 0.97x
  `torch.compile`'s time (geomean, up to 1.12x at 4k rows);
- backward: 4.5x to 6.0x native's speed (geomean 5.42x), and 0.70x
  `torch.compile`'s time (geomean, up to 1.01x at 4k rows).
