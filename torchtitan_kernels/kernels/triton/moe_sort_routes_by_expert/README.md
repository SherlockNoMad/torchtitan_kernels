# kernels/triton/moe_sort_routes_by_expert

The `triton` backend of
[`interfaces.moe_sort_routes_by_expert`](../../../interfaces/moe_sort_routes_by_expert.py):
hand-written Triton kernels (`kernels.py`) for the MoE dispatcher's sort of
the T x K routes by expert, run as custom ops by a `TritonOp`
(`__init__.py`).

Native sorts the routes with ATen's stable argsort, gathers each sorted row's
token (`x_TD[perm // K]`) and scatters `arange` into the inverse permutation.
The gather reads each token's row K times, and its backward, an accumulating
`index_put`, sorts the N = T x K row indices again before it adds each
token's rows. These kernels replace all of it; ATen's sort stays only for
keys wider than int16 (more than 32768 experts) past 8192 routes:

- Up to 8192 routes (an RL generator's decode steps and prefill chunks), one
  launch for the whole forward (`_fused_kernel`). A stable sort has one
  result: route n lands at its rank by (key, route), the number of routes
  with a smaller key or an equal key and a smaller route, so that rank is
  `row_of_route_N[n]`. A program takes one token and a column block: it
  counts its K routes' ranks over all N keys (one compare each, on the key
  shifted left past the route bits plus the route), writes them (the first
  column block's program) and copies the token's block to its K rows as one
  store. The keys are the ids cast to the sort dtype as native's `.to` does
  (wrapping), so padding ids of -1 sort as native's do. The counts grow as
  N^2; past 8192 routes the counting sort wins.
- Past 8192 routes, with uint8 or int16 keys (every model: E <= 32768), a
  stable counting sort in three launches. Buckets order like keys and hold
  one key each: the 256 uint8 keys, or the int16 keys -1 to 2044 (padding
  and up to 2045 experts) plus two outer buckets for the keys below and
  above. `_count_kernel`, per block of 256 to 1024 routes: the block's
  routes per bucket (`tl.histogram`) and each route's count of the block's
  earlier routes in its bucket, read off a sort of the block by (bucket,
  route) (`tl.sort`): position p minus the block's routes in lower buckets.
  `_offsets_kernel`, per group of 8 buckets: each bucket's routes in earlier
  blocks (an exclusive prefix over blocks in block order), the group's
  routes in lower buckets and the group's total. `_rank_kernel`, per route:
  `row_of_route_N` = the routes in lower groups and lower buckets of its
  group, plus its bucket's routes in earlier blocks, plus the earlier ones
  in its block: its position in the stable sort, ties in route order. A
  route in an outer bucket counts its bucket's routes before it by (key,
  route) over all N instead: exact, but slow if many routes have keys
  outside -1 to 2044 (more than 2045 experts; no model has more than 896).
  ATen's radix sort cost 30 to 59 us at 1k to 64k tokens (K = 10 and 16);
  these three take 10 to 50 us.
- Past 8192 routes with wider keys: the same ATen call as native,
  `torch.argsort(ids.to(sort_dtype), stable=True)`, and its inverse,
  `row_of_route_N[perm[n]] = n`.
- Copy, token-major: a program reads one token's row once and writes it to
  its K sorted rows, so `x_TD` is read once instead of K times.
- Backward, token-major: token t's gradient adds its K rows of the output
  gradient, found through `row_of_route_N` (no second sort), in ascending
  row order from +0, as `index_put`'s kernel does: rounding to the dtype after
  each add (`static_cast<scalar_t>(float(acc) + float(g))`), or, for D <= 32,
  where ATen takes its small-stride kernel, adding in float32 and rounding
  once.

## Inputs

CUDA `x_TD` `[T, D]` in bf16, fp16 or fp32 with D >= 2 and contiguous rows
(any row stride); int64 contiguous `topk_expert_ids_TK` `[T, K]` with
1 <= K <= 64 on the same device; an integer `expert_ids_sort_dtype`. Repeated
ids in a row are fine. `kernels.covers` checks these; other inputs raise
`ValueError`. At D = 1 ATen's gradient takes its stride-1 `index_put` kernel,
which sums 32 or more repeats of a row across a warp's lanes.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics; integer counts (or ATen's stable sort for keys wider than int16) |
| Bitwise with native | on the target below | a stable sort's positions (native's own sort for wide keys past 8192 routes), copies, and `index_put`'s order and rounding for the gradient |
| Batch invariant | yes | the sort is stable and each token's gradient adds only its own rows |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The gradient's order and rounding belong to ATen's `index_put`
kernels, which other torch builds can change. Nothing checks the target at
run time.

Verified bitwise against native on that target, every byte of `routed_ND`,
`row_of_route_N` and `x_TD`'s gradient:
- every model's (D, K, E) and D in {1, 7, 32, 33, 128} (around ATen's
  small-stride kernel at D = 32), K up to 64, E up to 40000 (int16 and int64
  sort keys); T in {1, 2, 17, 4096, 65536} in bf16 and up to 4096 in fp16
  and fp32; distinct ids and ids repeated within a token; 2 seeds each (1248
  runs);
- the one-launch forward (`routed_ND` and `row_of_route_N`): 260 random
  cases, T from 1 to 2048 with K in {1, 3, 6, 8, 10, 16, 64}, E from 2 to
  40000, D from 2 to 8192, bf16, fp16 and fp32, rows with a stride past D,
  distinct ids, repeated ids and 30% padding tokens (ids -1), 211 of them
  through the one-launch kernel;
- the counting sort (`routed_ND` and `row_of_route_N`): 367 random cases, T
  from 821 to 65536 with K in {4, 6, 8, 10, 16, 64}, E in {32, 256, 300, 512,
  896, 2045, 2046, 3000, 32768} (uint8 and int16 keys; ids past 2044 up to
  40k routes), D from 2 to 4096, bf16, fp16 and fp32, rows with a stride
  past D, distinct ids, repeated ids and 30% padding tokens, 300 of them
  through the counting sort; every model's (D, K, E) at T in {1024, 2048,
  4096, 8192, 16384, 65536}, distinct ids, with and without 30% padding
  tokens (228 runs, 194 through the counting sort). The backward reads only
  `row_of_route_N`, so it is unchanged wherever that is;
- past 2^31 elements of `routed_ND` (int64 indexing): Kimi K3 at T = 37500,
  Qwen3.8 2.4T-A95B at T = 26300 and gpt-oss 120b at T = 186500, forward and
  backward, and the counting sort's forward again (10% padding tokens).
  gpt-oss 120b passes 2^31 at 186k tokens per rank, Kimi K3 at 37k.

`tests/test_moe_sort_routes_by_expert.py` checks each claim at the test cases
(every model's at 2 to 256 tokens run the one-launch kernel, padding ids
included; three cases past 8192 routes run the counting sort: uint8 and
int16 keys, padding, and ids past 2044) and every model at 4096 tokens, and
that uncovered inputs raise.

## Performance

`python benchmarks/bench.py moe_sort_routes_by_expert` on GB300, bf16,
microseconds at 16k tokens (before the counting sort, which takes the
triton forward to 0.83x to 0.95x of these; see the last section):

| Models | Dims | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek V3 16B (+2) | D=2048 K=6 E=64 | 153.7 / 646.4 | 135.3 / 125.8 | 102.5 / 80.6 |
| DeepSeek V3 236B | D=5120 K=6 E=160 | 316.2 / 1534.9 | 307.5 / 383.8 | 209.0 / 178.7 |
| DeepSeek V3 671B | D=7168 K=8 E=256 | 556.9 / 2771.8 | 546.9 / 731.7 | 352.7 / 313.2 |
| DeepSeek V4 deepseek_v4_flash | D=4096 K=6 E=256 | 258.5 / 1239.5 | 249.7 / 296.0 | 174.1 / 146.1 |
| DeepSeek V4 deepseek_v4_pro | D=7168 K=6 E=384 | 440.5 / 2127.3 | 433.5 / 559.7 | 290.8 / 246.2 |
| gpt-oss 20b | D=2880 K=4 E=32 | 154.2 / 623.9 | 137.7 / 141.7 | 104.6 / 79.7 |
| gpt-oss 120b | D=2880 K=4 E=128 | 155.5 / 624.2 | 135.9 / 139.8 | 106.1 / 79.8 |
| Inkling 2 2-small | D=4608 K=8 E=384 | 381.4 / 1798.8 | 367.1 / 440.6 | 249.9 / 207.4 |
| Inkling 2 2-mini | D=2304 K=8 E=128 | 210.9 / 973.1 | 187.6 / 189.7 | 143.9 / 119.2 |
| Kimi K2.7 Kimi-K2.5 | D=7168 K=8 E=384 | 565.8 / 2771.8 | 557.4 / 730.3 | 363.6 / 312.5 |
| Kimi K3 Kimi-K3 (+1) | D=3584 K=16 E=896 | 540.4 / 2743.8 | 527.0 / 623.0 | 348.3 / 311.8 |
| Muse Spark 816B-A42B | D=4096 K=8 E=256 | 329.2 / 1605.7 | 318.0 / 383.4 | 213.3 / 185.8 |
| Qwen3 30B-A3B | D=2048 K=8 E=128 | 187.0 / 832.1 | 166.0 / 160.8 | 123.4 / 102.8 |
| Qwen3 235B-A22B | D=4096 K=8 E=128 | 330.1 / 1608.2 | 318.9 / 385.5 | 212.1 / 184.8 |
| Qwen3.5 35B-A3B (+2) | D=2048 K=8 E=256 | 185.9 / 832.2 | 166.0 / 162.3 | 124.1 / 102.4 |
| Qwen3.5 122B-A10B | D=3072 K=8 E=256 | 258.3 / 1219.6 | 243.2 / 270.9 | 168.9 / 145.9 |
| Qwen3.5 397B-A17B | D=4096 K=10 E=512 | 409.3 / 1991.6 | 397.1 / 469.6 | 267.9 / 227.9 |
| Qwen3.8 2.4T-A95B | D=8192 K=10 E=512 | 793.4 / 3925.1 | 778.1 / 1044.4 | 486.1 / 438.1 |
| Qwen3.8 Flash Next 125B-A6B | D=2560 K=10 E=512 | 278.2 / 1266.2 | 258.6 / 262.8 | 184.8 / 154.1 |

RL generator shapes (`bench.py moe_sort_routes_by_expert --regime rl`,
forward only under inference mode), microseconds, the kernels before the
one-launch forward -> with it (torch.compile, native), the former the mean
of runs before and after on the same GPU; at 1024 tokens and K >= 9 these
are before the counting sort (see the last section):

| Models | Dims | 16 tokens | 256 tokens | 1024 tokens |
|---|---|---|---|---|
| DeepSeek V3 16B (+2) | D=2048 K=6 E=64 | 19.2 -> 6.7 (14.8, 23.0) | 23.2 -> 10.7 (28.0, 31.2) | 37.0 -> 19.5 (40.8, 48.4) |
| DeepSeek V3 236B | D=5120 K=6 E=160 | 18.9 -> 6.7 (16.7, 23.0) | 24.5 -> 14.5 (31.2, 33.0) | 46.6 -> 25.1 (51.9, 57.8) |
| DeepSeek V3 671B | D=7168 K=8 E=256 | 18.9 -> 6.7 (16.9, 23.0) | 27.1 -> 12.8 (31.2, 35.3) | 52.0 -> 37.4 (57.8, 69.7) |
| DeepSeek V4 deepseek_v4_flash | D=4096 K=6 E=256 | 18.9 -> 6.7 (14.9, 22.6) | 24.1 -> 12.8 (31.1, 31.2) | 43.1 -> 23.0 (49.0, 53.8) |
| DeepSeek V4 deepseek_v4_pro | D=7168 K=6 E=384 | 18.9 -> 6.7 (16.9, 23.0) | 27.1 -> 12.8 (33.3, 37.3) | 61.7 -> 29.2 (65.1, 77.9) |
| Inkling 2 2-mini | D=2304 K=8 E=128 | 19.9 -> 6.6 (14.9, 21.7) | 24.5 -> 10.4 (29.2, 33.3) | 39.0 -> 25.1 (43.5, 53.6) |
| Inkling 2 2-small | D=4608 K=8 E=384 | 18.9 -> 6.7 (16.4, 23.9) | 27.1 -> 10.7 (32.1, 37.3) | 58.7 -> 29.4 (65.7, 75.4) |
| Kimi K2.7 Kimi-K2.5 | D=7168 K=8 E=384 | 18.9 -> 6.7 (15.0, 23.0) | 27.1 -> 12.8 (33.2, 39.4) | 67.0 -> 36.2 (73.9, 84.4) |
| Kimi K3 Kimi-K3 (+1) | D=3584 K=16 E=896 | 23.4 -> 6.7 (16.9, 29.2) | 31.1 -> 16.1 (37.4, 41.5) | 67.8 -> 67.7 (72.4, 84.1) |
| Muse Spark 816B-A42B | D=4096 K=8 E=256 | 18.9 -> 6.7 (14.9, 21.0) | 25.1 -> 10.7 (30.2, 31.3) | 45.2 -> 29.2 (49.7, 57.7) |
| Qwen3 235B-A22B | D=4096 K=8 E=128 | 18.9 -> 6.7 (14.9, 23.0) | 23.4 -> 10.7 (30.5, 31.2) | 45.2 -> 29.2 (49.1, 57.5) |
| Qwen3 30B-A3B | D=2048 K=8 E=128 | 18.9 -> 6.7 (14.9, 23.2) | 23.0 -> 9.8 (29.2, 31.2) | 38.4 -> 25.0 (44.5, 49.3) |
| Qwen3.5 122B-A10B | D=3072 K=8 E=256 | 18.9 -> 6.7 (16.9, 22.6) | 23.0 -> 10.7 (29.2, 31.3) | 41.2 -> 27.1 (47.6, 55.8) |
| Qwen3.5 35B-A3B (+2) | D=2048 K=8 E=256 | 20.0 -> 6.7 (16.5, 23.0) | 23.0 -> 8.7 (29.2, 31.2) | 39.0 -> 25.1 (45.2, 49.3) |
| Qwen3.5 397B-A17B | D=4096 K=10 E=512 | 23.0 -> 6.7 (39.4, 27.1) | 29.2 -> 12.8 (35.3, 37.4) | 60.2 -> 60.4 (67.7, 73.8) |
| Qwen3.8 2.4T-A95B | D=8192 K=10 E=512 | 23.0 -> 6.7 (38.2, 27.1) | 31.6 -> 16.9 (37.4, 41.5) | 74.4 -> 75.1 (81.3, 90.6) |
| Qwen3.8 Flash Next 125B-A6B | D=2560 K=10 E=512 | 23.0 -> 6.7 (39.5, 27.1) | 27.1 -> 12.8 (33.3, 35.3) | 57.8 -> 54.6 (61.5, 70.9) |
| gpt-oss 120b | D=2880 K=4 E=128 | 18.9 -> 6.7 (12.8, 21.0) | 23.0 -> 8.7 (28.9, 29.9) | 29.2 -> 12.8 (33.6, 37.4) |
| gpt-oss 20b | D=2880 K=4 E=32 | 19.0 -> 6.7 (14.8, 22.2) | 23.0 -> 8.7 (27.1, 29.2) | 29.0 -> 12.8 (33.3, 38.9) |

Over every model at 16, 64, 256, 1024, 2048 and 8192 tokens (114 cases):
0.56x the previous kernels' time (geomean; 0.28x to 0.72x in the 74 cases
up to 8192 routes, the same kernels past it), 0.50x torch.compile's (worst
0.94x, where the previous kernels took up to 1.48x) and 0.44x native's. Up
to 256 tokens a call is one launch, 6.6 to 17 us, where the previous kernels
took five (19 to 32 us).

Over every model at 4k, 16k, 64k and 256k tokens (76 cases), triton against
torch.compile: forward geomean 0.69x (worst 0.90x, Qwen3.5 35B-A3B at 4k),
backward 0.49x (worst 0.89x, Qwen3.8 Flash Next at 4k); against native:
forward 0.64x, backward 0.12x. At 64k tokens and up the forward reaches 71 to
83% of the DRAM roofline and the backward 90 to 107% (bench.py's roofline).

### Counting sort past 8192 routes

Main's kernels (ATen's sort past 8192 routes), these, main's again, on one
GPU; native and torch.compile from the same job. RL regime, forward kernel
time (CUPTI: the call's kernels summed, launch gaps left out), microseconds,
main -> these (torch.compile, native):

| Models | Dims | 1024 tokens | 2048 tokens | 8192 tokens |
|---|---|---|---|---|
| Qwen3.5 397B-A17B | D=4096 K=10 E=512 | 46.6 -> 23.8 (51.7, 61.9) | 61.5 -> 38.2 (69.5, 76.3) | 147.5 -> 124.0 (197.5, 208.4) |
| Kimi K3.1 Kimi-K3.1-Pro | D=3584 K=16 E=896 | 53.8 -> 30.1 (58.2, 71.3) | 71.5 -> 49.0 (78.6, 90.4) | 185.7 -> 164.5 (254.5, 263.7) |

Training regime, forward, `bench.py` microseconds (the backward is unchanged):

| Models | Dims | 4k tokens | 16k tokens | 64k tokens |
|---|---|---|---|---|
| Qwen3.5 397B-A17B | D=4096 K=10 E=512 | 98.9 -> 73.7 (117.4, 125.7) | 272.5 -> 242.4 (396.7, 409.7) | 940.6 -> 916.2 (1559.9, 1610.5) |
| Kimi K3.1 Kimi-K3.1-Pro | D=3584 K=16 E=896 | 120.9 -> 94.1 (139.7, 151.7) | 348.9 -> 322.8 (527.9, 539.2) | 1259.3 -> 1236.5 (2159.9, 2228.0) |

The sort's share, per-kernel CUPTI at K = 10 and 16: ATen's (key cast,
histogram, scan, two onesweep passes, inverse) 30 to 37 us up to 16k tokens
and 47 to 59 us at 64k; the counting sort's three kernels 10 to 18 us and
30 to 40 us. The copy is main's kernel.

Every model, main -> these, A/B/A on one GPU, triton only: RL forward
kernel time in the 40 cases past 8192 routes (1024 tokens at K >= 10, 2048
at K >= 6, all at 8192) 0.72x (geomean; 0.47x to 0.93x), the other 74 cases
unchanged code; training forward at 4k, 16k and 64k tokens 0.86x (57 cases;
0.64x to 0.99x), backward 1.00x (unchanged code; 0.98x to 1.01x).
