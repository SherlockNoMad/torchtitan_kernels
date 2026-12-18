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
  the output.
- Backward: a row pass adds `fl(dy * (1 + w)) * x` in the same order and keeps
  each row's coefficient for the pow's gradient. A pass in the order of
  ATen's column sum then writes the input gradient of the rows it visits and
  sums the weight's products; the shared column-sum module's final kernel
  combines the CTAs' sums. The products are never stored.

Every op rounds as native's does: no fma contraction, libdevice's `rsqrt` (as
ATen's), the mean as a multiply by ATen's fp32 mean factor and the mean's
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

Verified bitwise against native on that target, forward, input gradient and
weight gradient, through the interface, on each of the 19 distinct layouts of
the 52 model uses (flat D in {128, 1024, 2048, 2560, 3072, 4096, 5120, 8192};
contiguous heads, H in {1, 2, 4, 16} at D = 256; query halves of
`[T, H, 512]`, H in {6, 8, 16, 24, 32, 64}; the indexer's query columns, H = 4
at D = 128):
- at T in {1, 2, 7, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 255, 257, 511,
  1000, 1021, 1023, 1024, 1025, 2047, 2049, 4093, 4096, 8191, 16384, 32771},
  2 seeds each (T and T * H below 16 run native);
- at T in {65536, 100003, 131075, 262144}, where ATen splits the weight's sum
  over rows for 32-bit indexing.

`tests/test_offset_rmsnorm.py` checks each claim at the test cases.

## Performance

`python benchmarks/bench.py offset_rmsnorm` on GB300 (every model use, 52
per token count), microseconds at 16k tokens for one use of each dims:

| Use | dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Qwen3.5 0.8B attention_norm/ffn_norm/norm | D = 1024 | 154.0 / 346.5 | 17.6 / 37.4 | 17.3 / 45.2 |
| Qwen3.5 2B attention_norm/ffn_norm/norm | D = 2048 | 312.9 / 652.1 | 27.4 / 56.3 | 28.8 / 72.1 |
| Qwen3.5 4B attention_norm/ffn_norm/norm | D = 2560 | 384.1 / 802.6 | 35.6 / 79.1 | 36.7 / 88.3 |
| Qwen3.5 122B-A10B attention_norm/ffn_norm/norm | D = 3072 | 454.2 / 949.6 | 39.1 / 83.8 | 43.2 / 102.2 |
| Qwen3.5 397B-A17B attention_norm/ffn_norm/norm | D = 4096 | 594.4 / 1240.3 | 45.8 / 93.8 | 55.8 / 126.9 |
| Qwen3.5 27B attention_norm/ffn_norm/norm | D = 5120 | 732.8 / 1531.5 | 55.1 / 136.5 | 70.2 / 153.9 |
| Qwen3.8 2.4T-A95B attention_norm/ffn_norm/norm | D = 8192 | 1173.0 / 2620.9 | 84.1 / 170.0 | 84.2 / 228.3 |
| Qwen3.6 27B (TP4) k_norm | H = 1, D = 256 | 49.8 / 114.1 | 14.7 / 20.9 | 10.2 / 20.8 |
| Qwen3.5 27B k_norm | H = 4, D = 256 | 160.2 / 396.9 | 17.2 / 37.0 | 20.4 / 53.0 |
| Qwen3.5 35B-A3B q_norm | H = 16, D = 256 | 717.2 / 1370.2 | 45.3 / 93.3 | 58.6 / 151.5 |
| Qwen3.8 2.4T-A95B q_norm | H = 64, D = 256 | 2775.1 / 5364.1 | 158.7 / 286.3 | 209.2 / 508.5 |
| Qwen3.8 Flash Next 125B-A6B indexer.k_layernorm | D = 128 | 35.4 / 88.2 | 14.6 / 18.1 | 8.7 / 18.7 |
| Qwen3.8 Flash Next 125B-A6B indexer.q_layernorm | H = 4, D = 128 | 95.7 / 237.4 | 12.6 / 29.6 | 16.8 / 39.7 |

Speedup over native = native time / triton time; time relative to
`torch.compile` = triton time / torch.compile time. Geomean over the 52 uses
(range):

| tokens | fwd vs native | bwd vs native | fwd vs compile | bwd vs compile |
|---|---|---|---|---|
| 4096 | 6.21x (3.23x to 12.22x) | 5.73x (3.14x to 9.04x) | 0.95x (up to 1.30x) | 1.10x (up to 1.63x) |
| 16384 | 8.60x (3.65x to 13.93x) | 7.79x (4.59x to 11.48x) | 1.12x (up to 1.33x) | 1.28x (up to 1.78x) |
| 65536 | 11.12x (5.38x to 14.76x) | 9.64x (6.62x to 12.24x) | 1.22x (up to 1.63x) | 1.55x (up to 2.00x) |
| 262144 | 12.32x (from 8.18x) | 10.76x (from 8.39x) | 1.26x (up to 1.96x) | 1.33x (up to 2.21x) |

`torch.compile` isn't bitwise with native. Its backward fuses the input
gradient and the weight's sum into fewer passes. These kernels read `x` and
the output gradient twice: once for the row sums, once in the column-sum
order.
