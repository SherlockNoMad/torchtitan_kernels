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
token's rows. These kernels keep the sort and replace the rest:

- Sort: the same ATen call as native, `torch.argsort(ids.to(sort_dtype),
  stable=True)`. A stable sort has one result, so a sort of our own could
  only reproduce it; ATen's radix sort is the forward's largest fixed cost
  at 4k tokens (34 to 51 us of 49 to 154 us, measured at K = 8 and 16) and a
  small share at 64k. A counting sort for small T could shave it; it isn't
  done here.
- Inverse: `row_of_route_N[perm[n]] = n`, one small kernel.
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
| Deterministic | yes | fixed launch shapes, no atomics; ATen's stable sort |
| Bitwise with native | on the target below | native's own sort, copies, and `index_put`'s order and rounding for the gradient |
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
- past 2^31 elements of `routed_ND` (int64 indexing): Kimi K3 at T = 37500,
  Qwen3.8 2.4T-A95B at T = 26300 and gpt-oss 120b at T = 186500, forward and
  backward. gpt-oss 120b passes 2^31 at 186k tokens per rank, Kimi K3 at 37k.

`tests/test_moe_sort_routes_by_expert.py` checks each claim at the test cases
and every model at 4096 tokens, and that uncovered inputs raise.

## Performance

`python benchmarks/bench.py moe_sort_routes_by_expert` on GB300, bf16,
microseconds at 16k tokens:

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

Over every model at 4k, 16k, 64k and 256k tokens (76 cases), triton against
torch.compile: forward geomean 0.69x (worst 0.90x, Qwen3.5 35B-A3B at 4k),
backward 0.49x (worst 0.89x, Qwen3.8 Flash Next at 4k); against native:
forward 0.64x, backward 0.12x. At 64k tokens and up the forward reaches 71 to
83% of the DRAM roofline and the backward 90 to 107% (bench.py's roofline).
