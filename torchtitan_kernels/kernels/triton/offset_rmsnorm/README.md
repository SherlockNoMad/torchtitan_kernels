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
| Qwen3.5 0.8B attention_norm/ffn_norm/norm | D = 1024 | 153.8 / 347.0 | 18.1 / 37.2 | 18.9 / 33.3 |
| Qwen3.5 2B attention_norm/ffn_norm/norm | D = 2048 | 312.8 / 653.7 | 27.1 / 55.4 | 27.4 / 46.1 |
| Qwen3.5 4B attention_norm/ffn_norm/norm | D = 2560 | 384.7 / 802.6 | 36.1 / 78.3 | 36.2 / 53.9 |
| Qwen3.5 122B-A10B attention_norm/ffn_norm/norm | D = 3072 | 453.3 / 949.5 | 39.3 / 82.6 | 37.4 / 61.4 |
| Qwen3.5 397B-A17B attention_norm/ffn_norm/norm | D = 4096 | 595.0 / 1239.5 | 45.6 / 95.1 | 46.8 / 77.1 |
| Qwen3.5 27B attention_norm/ffn_norm/norm | D = 5120 | 732.7 / 1532.1 | 55.8 / 137.5 | 59.9 / 98.5 |
| Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm | D = 8192 | 1173.4 / 2617.0 | 84.4 / 170.1 | 84.5 / 140.9 |
| Qwen3.6 27B (TP4) k_norm | H = 1, D = 256 | 49.7 / 115.2 | 14.9 / 21.0 | 10.8 / 16.9 |
| Qwen3.5 27B k_norm | H = 4, D = 256 | 160.8 / 398.5 | 16.9 / 39.0 | 18.9 / 35.6 |
| Qwen3.5 35B-A3B q_norm | H = 16, D = 256 | 717.6 / 1356.9 | 46.0 / 92.9 | 47.1 / 78.3 |
| Qwen3.8 2.4T-A95B q_norm | H = 64, D = 256 | 2776.7 / 5363.2 | 158.2 / 287.4 | 158.4 / 248.6 |
| Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm | D = 128 | 37.4 / 85.8 | 14.9 / 18.9 | 8.7 / 12.8 |
| Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm | H = 4, D = 128 | 96.8 / 237.1 | 12.8 / 30.8 | 13.3 / 23.1 |

Speedup over native = native time / triton time; time relative to
`torch.compile` = triton time / torch.compile time. Geomean over the 52 uses
(range):

| tokens | fwd vs native | bwd vs native | fwd vs compile | bwd vs compile |
|---|---|---|---|---|
| 4096 | 6.33x (3.24x to 15.28x) | 7.97x (4.26x to 17.16x) | 0.97x (up to 1.20x) | 0.79x (up to 1.00x) |
| 16384 | 9.80x (4.29x to 17.53x) | 12.49x (6.67x to 21.57x) | 0.99x (up to 1.12x) | 0.79x (up to 0.98x) |
| 65536 | 13.59x (6.43x to 18.26x) | 17.53x (10.33x to 22.33x) | 1.01x (up to 1.08x) | 0.86x (up to 0.96x) |
| 262144 | 15.53x (11.61x to 18.45x) | 20.75x (16.41x to 22.47x) | 1.00x (up to 1.05x) | 0.69x (up to 0.98x) |

`torch.compile` isn't bitwise with native. Both backwards read `x` and the
output gradient once and fuse the input gradient with the weight's partial
sums. The flat backward moves its bytes at 76% to 80% of the DRAM roofline
at 64k tokens (from D = 2048) and at 79% to 83% at 256k (an elementwise
kernel reaches 88%). With fewer rows, latency sets its time: a program holds a row's `x`, output gradient and weight in
registers (about 230 per thread at D = 4096, so 2 programs per SM), and each
row waits for its loads, two barriers and the 32-add chains of its sum. At
4096 rows a chain of ATen's weight sum has only 4 rows (D = 4096), so the
start-up weighs more. The per-head backward at H = 1 and 2 (about 17 and
23 us at 16k tokens) is short enough for launch and latency to dominate.
