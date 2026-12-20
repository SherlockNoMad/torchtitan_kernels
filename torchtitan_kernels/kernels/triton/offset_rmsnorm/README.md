# kernels/triton/offset_rmsnorm

The `triton` backend of
[`interfaces.offset_rmsnorm`](../../../interfaces/offset_rmsnorm.py):
hand-written Triton kernels (`kernels.py`) for Qwen3.5's OffsetRMSNorm,
`(1 + weight_D) * x_TD * rsqrt(mean(x_TD^2, -1) + eps)`, run as custom ops by
a `TritonOp` (`__init__.py`).

Native runs one ATen kernel per op in fp32: the cast, `x * x`, the mean over
D (ATen's row sum times its mean factor), `+ eps`, `rsqrt`, the two muls and
the cast back. Its backward runs each op's backward formula: the sum over D of
`grad * x` for rstd (the mul's `sum_to_size`), rsqrt's and the mean's
formulas, the pow's and the mul's input gradients added, and the sum over the
rows of `grad * x_hat` for the weight. These kernels:

- Forward: one program per block of rows. It adds each row's squares in the
  order of ATen's row sum, keeps the row's rstd for the backward, then writes
  the output. At D = 128 and 256 the row stays in registers between the two
  (one read of `x`); wider rows are read again from cache.
- Backward at D = 128 and 256: one pass in the order of ATen's column sum.
  Each program is one of ATen's CTAs and owns whole rows: per step it takes
  the rows of its four accumulators, adds each row's `fl(dy * (1 + w)) * x`
  in the order of ATen's row sum, then writes the input gradients and adds
  the weight's products. `x` and the output gradient are read once from
  DRAM.
- Backward at D = 5120, and at D = 3072 below 16384 rows (faster there): a
  row pass adds `fl(dy * (1 + w)) * x` in the same order and keeps each
  row's coefficient for the pow's gradient. A pass in the order of ATen's
  column sum then writes the input gradient of the rows it visits and sums
  the weight's products.
- Backward at other D: one pass, with one program per accumulator of
  ATen's column sum (CTA, warp, accumulator). It visits that accumulator's
  rows in order, with the next row's loads in flight, and keeps the row's
  weight products in registers. The row is held in the layout of ATen's row
  sum (each lane's columns of every chunk within one thread), so the row sum
  is in-thread cumulative sums plus the lane trees, with no second read. A
  small kernel then adds each CTA's four accumulators per warp and its warps
  as ATen does.
- Both backwards end with the column-sum module's last step (the same
  order), launched with its chains over the CTAs software-pipelined. The
  products are never stored (at wider D each accumulator's sum is).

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
  255, 256, 257, 1000, 1023, 1024, 1025, 4096, 8191, 16384, 32771}, 2 seeds
  each (T and T * H below 16 run native);
- on the same layouts at T in {65536, 100003, 131075, 262144}, where ATen
  splits the weight's sum over rows for 32-bit indexing;
- at D in {64, 128, 132, 256, 512, 1000, 1024, 2048, 2052, 2560, 3072, 4096,
  4100, 5120, 8160, 8192, 8196, 12288, 16384, 16388} and T in {16, 17, 129,
  1000, 4096, 20001, 70001}, flat, as `[T, 3, D + 4][..., :D]` and as
  unevenly spaced heads (`[T, 4 D + 64][:, :3 D]`), each also with zero rows,
  -0 output gradients and negative weights (D = 64 and 16388 run native).

`tests/test_offset_rmsnorm.py` checks each claim at the test cases.

## Performance

`python benchmarks/bench.py offset_rmsnorm` on GB300 (every model use, 52
per token count), microseconds at 16k tokens for one use of each dims:

| Use | dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.5 0.8B attention_norm/ffn_norm/norm | D = 1024 | 152.4 / 343.4 | 18.2 / 38.4 | 19.0 / 37.6 |
| Qwen3.5 2B attention_norm/ffn_norm/norm | D = 2048 | 308.1 / 646.9 | 27.1 / 55.9 | 27.3 / 58.0 |
| Qwen3.5 4B attention_norm/ffn_norm/norm | D = 2560 | 379.5 / 793.3 | 35.9 / 80.0 | 36.0 / 71.5 |
| Qwen3.5 122B-A10B attention_norm/ffn_norm/norm | D = 3072 | 447.5 / 938.5 | 37.7 / 84.0 | 37.6 / 92.9 |
| Qwen3.5 397B-A17B attention_norm/ffn_norm/norm | D = 4096 | 584.5 / 1226.6 | 45.8 / 94.3 | 46.5 / 99.0 |
| Qwen3.5 27B attention_norm/ffn_norm/norm | D = 5120 | 722.6 / 1515.7 | 55.6 / 137.8 | 59.1 / 158.5 |
| Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm | D = 8192 | 1155.7 / 2584.8 | 84.3 / 168.6 | 84.3 / 162.2 |
| Qwen3.6 27B (TP4) k_norm | H = 1, D = 256 | 49.9 / 113.3 | 10.1 / 21.2 | 10.0 / 19.2 |
| Qwen3.5 27B k_norm | H = 4, D = 256 | 158.4 / 394.6 | 17.2 / 39.6 | 17.1 / 37.6 |
| Qwen3.5 35B-A3B q_norm | H = 16, D = 256 | 703.5 / 1349.5 | 45.8 / 91.7 | 46.2 / 80.6 |
| Qwen3.8 2.4T-A95B q_norm | H = 64, D = 256 | 2720.3 / 5291.1 | 158.4 / 282.4 | 157.4 / 250.9 |
| Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm | D = 128 | 37.5 / 88.2 | 8.9 / 19.2 | 8.9 / 15.1 |
| Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm | H = 4, D = 128 | 94.9 / 238.1 | 13.0 / 32.9 | 13.0 / 23.3 |

Speedup over native = native time / triton time; time relative to
`torch.compile` = triton time / torch.compile time. Geomean over the 52 uses
(range):

| tokens | fwd vs native | bwd vs native | fwd vs compile | bwd vs compile |
|---|---|---|---|---|
| 4096 | 6.38x (3.10x to 15.36x) | 7.14x (3.60x to 16.87x) | 0.96x (up to 1.20x) | 0.88x (up to 1.23x) |
| 16384 | 9.80x (4.21x to 17.28x) | 11.12x (5.62x to 21.09x) | 1.01x (up to 1.11x) | 0.87x (up to 1.16x) |
| 65536 | 13.44x (6.28x to 17.91x) | 15.92x (9.36x to 21.91x) | 1.00x (up to 1.05x) | 0.93x (up to 1.15x) |
| 262144 | 15.32x (11.67x to 18.20x) | 19.07x (12.26x to 22.05x) | 1.00x (up to 1.06x) | 0.74x (up to 1.10x) |

`torch.compile` isn't bitwise with native. Its backward reads `x` and the
output gradient once and fuses the input gradient with the weight's partial
sums. These kernels do the same at every D but 5120 (and 3072 below 16384
rows), where the two-pass backward is as fast. The rest of the gap is at
few rows per accumulator of ATen's weight sum (D = 4096 at 4096 rows: 1024
accumulators of 4 rows each), and at D = 3072 and 5120.
