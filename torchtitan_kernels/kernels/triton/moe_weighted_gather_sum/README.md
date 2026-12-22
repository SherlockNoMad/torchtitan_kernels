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

- Forward: a program takes a column block of 1 or 2 tokens, gathers each
  token's K rows by `row_of_route_N` and adds their products. Consecutive
  programs take consecutive columns of the same tokens. The block is 512
  columns over 2 warps, except at K >= 16, and at K >= 8 up to 8192 routes
  (an RL generator's decode steps and prefill chunks), where it is 256
  columns over one warp (128 when that leaves under 2048 programs): twice
  the programs or more, each lane with its K rows' 16-byte loads in flight.
  At 16 tokens a 512-column layout leaves 112 to 256 programs of 2 warps for
  152 SMs.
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

Autograd saves the inputs alone (`TritonOp`'s `saved_results=()`: the
backward doesn't read the output), as much as native, which saves its
gathered copy of the rows in place of the rows themselves.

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
- the forward's one-warp layout: 295 random cases, T from 2 to 2048, D from
  128 to 7168, K in {8, 10, 16, 20}, bf16 and fp32 (output);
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
| Kimi K3 Kimi-K3 (+1) | 3584, 16 | 4269.2 / 7488.7 | 1678.0 / 799.5 | 296.6 / 590.5 |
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

The Kimi K3 row is the one-warp forward layout (K = 16), re-measured with
one torch.compile try: 0.96x the 2-warp layout's forward time at 4k, 16k and
64k tokens (A/B/A on one GPU), 0.93x to 0.94x right after 30 ms of GEMMs.

RL generator shapes (`bench.py moe_weighted_gather_sum --regime rl`, forward
only under inference mode), microseconds, the previous layout (the mean of
runs before and after on the same GPU) -> this one (torch.compile, native):

| Models | Dims | 16 tokens | 64 tokens | 256 tokens | 1024 tokens |
|---|---|---|---|---|---|
| DeepSeek V3 16B (+2) | D=2048 K=6 | 6.9 -> 7.3 (8.9, 17.1) | 7.5 -> 7.1 (8.9, 19.3) | 9.0 -> 8.9 (10.9, 29.4) | 13.0 -> 13.0 (15.1, 70.4) |
| DeepSeek V3 236B | D=5120 K=6 | 8.1 -> 8.1 (8.9, 19.1) | 8.9 -> 8.9 (8.9, 24.1) | 11.0 -> 11.0 (11.0, 49.9) | 19.2 -> 19.2 (22.8, 172.7) |
| DeepSeek V3 671B (+1) | D=7168 K=8 | 8.9 -> 8.9 (8.9, 19.8) | 9.8 -> 8.9 (15.8, 31.4) | 15.0 -> 13.0 (37.5, 78.5) | 30.1 -> 29.4 (121.6, 299.7) |
| DeepSeek V4 deepseek_v4_flash | D=4096 K=6 | 8.5 -> 8.0 (8.8, 19.1) | 8.9 -> 8.9 (8.9, 23.3) | 11.0 -> 11.0 (10.9, 43.6) | 17.2 -> 17.1 (19.2, 139.1) |
| DeepSeek V4 deepseek_v4_pro | D=7168 K=6 | 8.9 -> 8.9 (8.9, 19.1) | 8.9 -> 8.9 (8.9, 27.4) | 12.8 -> 12.5 (13.0, 62.3) | 23.6 -> 23.4 (27.6, 234.2) |
| Inkling 2 2-mini | D=2304 K=8 | 9.0 -> 7.9 (8.9, 17.8) | 8.9 -> 8.3 (10.9, 19.6) | 10.9 -> 9.2 (17.1, 37.5) | 15.1 -> 15.1 (44.8, 105.2) |
| Inkling 2 2-small | D=4608 K=8 | 8.9 -> 6.9 (8.9, 17.8) | 8.9 -> 8.9 (13.0, 25.3) | 11.3 -> 11.0 (25.7, 56.0) | 23.3 -> 21.2 (81.3, 201.6) |
| Kimi K3 Kimi-K3 (+1) | D=3584 K=16 | 11.0 -> 8.5 (8.9, 19.1) | 12.0 -> 8.9 (15.1, 31.5) | 14.5 -> 13.0 (33.5, 76.8) | 29.4 -> 27.8 (112.1, 301.2) |
| Muse Spark 816B-A42B (+1) | D=4096 K=8 | 8.9 -> 6.9 (8.9, 19.1) | 8.9 -> 8.9 (11.2, 25.3) | 11.5 -> 10.9 (24.5, 51.9) | 21.2 -> 19.6 (72.5, 179.1) |
| Qwen3 30B-A3B (+3) | D=2048 K=8 | 9.0 -> 6.9 (8.9, 19.0) | 8.9 -> 8.9 (8.9, 19.2) | 10.7 -> 9.0 (17.1, 33.4) | 15.1 -> 13.7 (41.0, 88.8) |
| Qwen3.5 122B-A10B | D=3072 K=8 | 9.0 -> 6.9 (8.9, 19.1) | 9.3 -> 8.9 (10.9, 23.2) | 10.9 -> 11.0 (19.4, 43.6) | 17.9 -> 17.1 (58.0, 138.1) |
| Qwen3.5 397B-A17B | D=4096 K=10 | 8.9 -> 6.9 (8.9, 19.1) | 10.0 -> 8.9 (15.1, 27.3) | 12.7 -> 12.1 (35.6, 60.1) | 23.3 -> 23.2 (121.5, 221.8) |
| Qwen3.8 2.4T-A95B | D=8192 K=10 | 8.9 -> 8.9 (11.0, 21.7) | 11.0 -> 10.9 (21.8, 36.9) | 16.7 -> 16.2 (64.2, 111.3) | 36.4 -> 36.4 (236.3, 416.4) |
| Qwen3.8 Flash Next 125B-A6B | D=2560 K=10 | 9.0 -> 6.9 (8.8, 19.1) | 10.6 -> 8.9 (12.8, 23.2) | 11.4 -> 10.9 (25.3, 43.3) | 19.1 -> 19.2 (79.9, 146.3) |
| gpt-oss 20b (+1) | D=2880 K=4 | 8.6 -> 7.6 (8.8, 18.0) | 8.0 -> 7.4 (8.9, 19.1) | 8.9 -> 8.9 (9.2, 29.4) | 13.0 -> 13.0 (13.3, 70.4) |

At 16 to 8192 tokens (90 cases): 0.95x the previous layout's time (geomean)
and 0.49x torch.compile's (the previous 0.51x, worst 1.24x: Kimi K3 at 16
tokens, now 0.96x). bench.py's times fall on its 2 us steps up to about 256
tokens; each call's kernel time from the CUDA profiler (CUPTI, L2 flushed,
median of 20) gives 0.92x the previous layout's (0.48x at best, Kimi K3 at
16 tokens: 5.87 -> 2.82 us) and 0.41x torch.compile's (worst 0.95x).

Native runs at 6% to 7% of the roofline (bench.py's `%roofline`) either way:
it materializes the fp32 `[T, K, D]` products and gathers the rows twice.
These kernels reach 79% to 88% of the roofline at 64k tokens.
