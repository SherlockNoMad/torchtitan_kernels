# kernels/triton/moe_weighted_gather_sum

The `triton` backend of
[`interfaces.moe_weighted_gather_sum`](../../../interfaces/moe_weighted_gather_sum.py):
hand-written Triton kernels (`kernels.py`) for the MoE token combine,
`out_TD[t] = sum_k(routed_output_ND[row_of_route_N[t * K + k]] *
topk_scores_TK[t, k])` in fp32, rounded once, run as custom ops by a
`TritonOp` (`__init__.py`).

Native gathers the expert outputs into router order (a copy of all N rows,
which autograd saves), multiplies them by the scores into an fp32
`[T, K, D]` tensor, sums over K and casts. Backward multiplies the fp32
gradient by the scores (rounded to the rows' dtype) and by the rows (another
fp32 `[T, K, D]`, summed over D for the scores' gradient), then gathers the
rows' gradient back into expert-sorted order. These kernels make one pass
each way, with no fp32 `[T, K, D]` temporaries:

- Forward: a program takes 512 columns of 1 or 2 tokens, gathers each
  token's K rows by `row_of_route_N` and adds their products. Consecutive
  programs take consecutive columns of the same tokens.
- Backward: a program takes a block of routes (route r is token r // K) and
  walks D in the chunks of ATen's row order. For each chunk it writes the
  routes' gradient rows to their expert-sorted rows and adds the products
  `grad * row` into fp32 accumulators, which give the scores' gradient at
  the end.

The orders are ATen's:

- The sum over K runs over a strided dim, so one thread adds each output's K
  values: into 4 accumulators from +0, value k into accumulator k % 4 in
  order, then `((a0 + a1) + a2) + a3` (`thread_reduce` in `Reduce.cuh`).
- The scores' gradient is autograd's sum over D of the broadcast product,
  ATen's row reduction over N rows of D fp32 values, as
  `kernels/triton/row_sum_order.py` models it: from 16 rows, 32 lanes per
  row (512 from D = 8164 on), 4 accumulators per lane, then the lane trees.

Every product and sum rounds as native's does: products in fp32 and no fma
contraction (kernels compile with fp fusion off), the output and the rows'
gradient rounded once (round to nearest even).

## Inputs

Contiguous bf16 or fp32 `routed_output_ND` `[N, D]` with `output_dtype` its
dtype, contiguous fp32 `topk_scores_TK` `[T, K]` with N = T * K >= 16, and
contiguous int64 `row_of_route_N` `[N]`, with D a multiple of 4 from 128 to
16384. `kernels.covers` checks these, and the triton entry raises
`ValueError` for other inputs: below 16 routes ATen gives each row of the
scores' gradient more lanes, another order. `row_of_route_N` must be a
permutation of `range(N)` (the contract; not checked). The output gradient
can have any layout: native's bits don't depend on it, and the backward reads
a contiguous copy.

Autograd saves the inputs and the output (`TritonOp` saves every result,
though the backward doesn't read the output): T * D values more than native,
which saves its gathered copy of the rows in place of the rows themselves.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, ATen's orders for the K-sum and the scores' gradient |
| Batch invariant | no | native isn't: ATen's row order for the scores' gradient changes below 16 rows, which these kernels don't take |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Both orders belong to ATen's reduction; other torch builds or GPUs can change
them. Nothing checks the target at run time.

Verified bitwise against native on that target (the output and both
gradients):
- the models' (D, K) and (136, 3), (128, 1), (2048, 5), (2048, 7), (2048, 12),
  (8160, 2), (8164, 2) (32 vs 512 lanes) and (16384, 4), at T in {8, 16, 17,
  63, 129, 256, 1000, 1025, 4096, 16384} with 16 routes or more, bf16, and
  fp32 at 129 tokens: 252 runs;
- zero and negative-zero rows, zero scores and negative-zero gradients;
- 16384 to 90000 tokens: past 2^31 elements in `routed_output_ND` (int64
  offsets), and K = 6 from 2^30 elements, where the forward streams the rows
  with the default caching.

`tests/test_moe_weighted_gather_sum.py` checks each claim at the test cases
(8, 129 and 256 tokens at every model's dims) and every model at 4096 tokens.

## Performance

`python benchmarks/bench.py moe_weighted_gather_sum --compile-tries 3` on
GB300 (torch.compile the fastest of 3 compiles), microseconds at 16k tokens:

| Models | D, K | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek V3 16B (+2) | 2048, 6 | 992.0 / 1681.5 | 83.3 / 179.7 | 76.5 / 145.0 |
| DeepSeek V3 236B | 5120, 6 | 2410.0 / 4113.8 | 189.0 / 480.0 | 178.0 / 347.1 |
| DeepSeek V3 671B (+1) | 7168, 8 | 4330.5 / 7530.7 | 1835.6 / 840.1 | 334.6 / 603.4 |
| DeepSeek V4 deepseek_v4_flash | 4096, 6 | 1928.2 / 3284.7 | 148.2 / 372.7 | 144.1 / 279.2 |
| DeepSeek V4 deepseek_v4_pro | 7168, 6 | 3348.7 / 5737.9 | 258.8 / 641.7 | 244.8 / 482.2 |
| gpt-oss 20b (+1) | 2880, 4 | 953.1 / 1559.7 | 84.7 / 208.2 | 77.7 / 149.6 |
| Inkling 2 2-mini | 2304, 8 | 1438.5 / 2488.6 | 602.7 / 261.9 | 113.3 / 203.5 |
| Inkling 2 2-small | 4608, 8 | 2810.0 / 4881.5 | 1189.8 / 572.9 | 217.8 / 393.9 |
| Kimi K3 Kimi-K3 (+1) | 3584, 16 | 4267.1 / 7484.6 | 1678.0 / 799.5 | 310.0 / 590.6 |
| Muse Spark 816B-A42B (+1) | 4096, 8 | 2490.8 / 4326.9 | 1051.3 / 484.1 | 193.2 / 350.5 |
| Qwen3 30B-A3B (+3) | 2048, 8 | 1275.4 / 2208.1 | 533.1 / 228.0 | 97.2 / 181.3 |
| Qwen3.5 122B-A10B | 3072, 8 | 1886.0 / 3274.9 | 799.3 / 350.7 | 148.1 / 265.9 |
| Qwen3.5 397B-A17B | 4096, 10 | 3102.2 / 5389.1 | 1839.1 / 594.6 | 223.9 / 432.8 |
| Qwen3.8 2.4T-A95B | 8192, 10 | 6162.7 / 10916.8 | 3669.1 / 1172.4 | 437.0 / 903.9 |
| Qwen3.8 Flash Next 125B-A6B | 2560, 10 | 1965.8 / 3407.4 | 1160.9 / 355.0 | 154.3 / 275.5 |

Over every model at 4k, 16k and 64k tokens (45 cases):
- forward: 9.9x to 14.4x native's speed (geomean 12.8x), and 0.30x
  `torch.compile`'s time (geomean). At K <= 6 Inductor's fused kernel
  reaches 81% to 88% of the DRAM roofline at 64k tokens and these kernels
  take 0.87x to 0.997x its time (0.95x to 0.997x at 64k, where both are near
  the roofline: DeepSeek V4 flash is 542.0 vs 543.6 us); at K >= 8 its kernel
  runs at 10% to 16% of the roofline, and these take 0.12x to 0.23x its time;
- backward: 9.3x to 13.0x native's speed (geomean 11.7x), and 0.77x
  `torch.compile`'s time (geomean; 0.66x to 0.93x).

Native runs at 6% to 7% of the roofline (bench.py's `%roofline`) either way:
it materializes the fp32 `[T, K, D]` products and gathers the rows twice.
These kernels reach 79% to 88% of the roofline at 64k tokens.
