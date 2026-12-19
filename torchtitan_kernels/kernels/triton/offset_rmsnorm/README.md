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
- Backward at D = 128 and 256, and at D = 1024 from 16384 rows: one pass in
  the order of ATen's column sum. Each program is one of ATen's CTAs and owns
  whole rows: per step it takes the rows of its four accumulators, adds each
  row's `fl(dy * (1 + w)) * x` in the order of ATen's row sum, then writes
  the input gradients and adds the weight's products. `x` and the output
  gradient are read once from DRAM.
- Backward at other D: a row pass adds `fl(dy * (1 + w)) * x` in the same
  order and keeps each row's coefficient for the pow's gradient. A pass in
  the order of ATen's column sum then writes the input gradient of the rows
  it visits and sums the weight's products.
- Both backwards end with the column-sum module's last step (the same
  order), launched with its chains over the CTAs software-pipelined. The
  products are never stored.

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
contiguous bf16 or fp32 `weight_D` `[D]`; any `eps`. `kernels.covers` checks
these; other inputs raise `ValueError`. Below 16 rows ATen gives each row more
lanes, in another order.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's row-sum and column-sum orders |
| Batch invariant | no | as native: the weight's gradient sums over rows in an order that changes with the row count, and so do native's row sums below 16 rows (which the kernels don't take) |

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
  each (the kernels don't take T or T * H below 16);
- on the same layouts at T in {65536, 100003, 131075, 262144}, where ATen
  splits the weight's sum over rows for 32-bit indexing;
- at D in {64, 128, 132, 256, 512, 1000, 1024, 2048, 2052, 2560, 3072, 4096,
  4100, 5120, 8160, 8192, 8196, 12288, 16384, 16388} and T in {16, 17, 129,
  1000, 4096, 20001, 70001}, flat, as `[T, 3, D + 4][..., :D]` and as
  unevenly spaced heads (`[T, 4 D + 64][:, :3 D]`), each also with zero rows,
  -0 output gradients and negative weights (the kernels don't take D = 64
  and 16388).

`tests/test_offset_rmsnorm.py` checks each claim at the test cases.

## Performance

`python benchmarks/bench.py offset_rmsnorm` on GB300 (every model use, 52
per token count), microseconds at 16k tokens for one use of each dims:

| Use | dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.5 0.8B attention_norm/ffn_norm/norm | D = 1024 | 153.9 / 346.5 | 16.9 / 37.0 | 17.3 / 43.0 |
| Qwen3.5 2B attention_norm/ffn_norm/norm | D = 2048 | 312.4 / 652.9 | 26.6 / 53.9 | 27.6 / 72.5 |
| Qwen3.5 4B attention_norm/ffn_norm/norm | D = 2560 | 383.5 / 802.7 | 35.3 / 79.4 | 36.8 / 88.1 |
| Qwen3.5 122B-A10B attention_norm/ffn_norm/norm | D = 3072 | 454.3 / 949.2 | 39.1 / 82.2 | 37.0 / 101.3 |
| Qwen3.5 397B-A17B attention_norm/ffn_norm/norm | D = 4096 | 592.4 / 1240.8 | 45.2 / 93.8 | 45.9 / 127.1 |
| Qwen3.5 27B attention_norm/ffn_norm/norm | D = 5120 | 733.6 / 1532.5 | 55.2 / 138.1 | 59.5 / 153.8 |
| Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm | D = 8192 | 1174.4 / 2620.8 | 84.3 / 170.1 | 83.9 / 230.7 |
| Qwen3.6 27B (TP4) k_norm | H = 1, D = 256 | 49.3 / 114.2 | 15.1 / 21.7 | 9.9 / 17.9 |
| Qwen3.5 27B k_norm | H = 4, D = 256 | 159.9 / 398.1 | 16.8 / 39.5 | 16.6 / 37.0 |
| Qwen3.5 35B-A3B q_norm | H = 16, D = 256 | 717.3 / 1370.9 | 45.9 / 89.2 | 45.4 / 79.5 |
| Qwen3.8 2.4T-A95B q_norm | H = 64, D = 256 | 2778.6 / 5366.9 | 157.9 / 273.7 | 157.5 / 250.3 |
| Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm | D = 128 | 37.0 / 86.2 | 15.2 / 18.7 | 8.8 / 15.2 |
| Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm | H = 4, D = 128 | 95.3 / 238.1 | 13.3 / 29.6 | 12.8 / 23.6 |

Speedup over native = native time / triton time; time relative to
`torch.compile` = triton time / torch.compile time. Geomean over the 52 uses
(range):

| tokens | fwd vs native | bwd vs native | fwd vs compile | bwd vs compile |
|---|---|---|---|---|
| 4096 | 6.72x (3.01x to 15.64x) | 7.30x (4.12x to 17.14x) | 0.88x (up to 1.16x) | 0.88x (up to 1.30x) |
| 16384 | 10.15x (4.19x to 17.64x) | 10.92x (5.66x to 21.44x) | 0.95x (up to 1.08x) | 0.91x (up to 1.36x) |
| 65536 | 13.81x (6.32x to 18.29x) | 15.39x (9.86x to 22.38x) | 1.00x (up to 1.04x) | 0.99x (up to 1.51x) |
| 262144 | 15.63x (from 12.13x) | 18.48x (from 12.08x) | 1.00x (up to 1.06x) | 0.78x (up to 1.46x) |

`torch.compile` isn't bitwise with native. Its backward reads `x` and the
output gradient once and fuses the input gradient with the weight's partial
sums. These kernels do the same at D = 128 and 256 (and 1024 from 16384
rows). At wider D they read both twice, once for the row sums and once in
the column-sum order: holding ATen's 16 accumulators per column (4 per warp,
4 warps) for a whole row doesn't fit in registers there. That costs up to
1.5x of `torch.compile`'s backward time at D = 2048 to 4096.
