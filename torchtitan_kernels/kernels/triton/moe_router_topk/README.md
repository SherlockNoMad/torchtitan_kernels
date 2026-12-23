# kernels/triton/moe_router_topk

The `triton` backend of
[`interfaces.moe_router_topk`](../../../interfaces/moe_router_topk.py): a
hand-written Triton kernel (`kernels.py`) for the MoE router's expert
selection, `topk(scores + bias, K, sorted=False)`, run as a custom op by a
`TritonOp` (`__init__.py`). It is forward only: the ids carry no gradient,
and the wrapper detaches its inputs.

Native adds the bias in one kernel and runs ATen's radix-select `topk` in
another, one block per token, a few passes over each row. This kernel keeps
the rows in one warp's registers (a row spans 32 lanes from 256 experts, and
at least K lanes, as few as 4, below), reads each score once, adds the bias
(one fp32 add, as native's) and picks the K largest, one per round. The K-th
key splits the K ids: those above it go first in ascending id, then those
equal to it in ascending id.

Every comparison is on a key that orders the floats as ATen's radix-select
`topk` does: -0 below +0, NaN above everything, equal only for equal bits;
a pick is the largest key, then its first index (two plain reductions), so
ties go to the smaller index. That and the column order are what
`topk(sorted=False)` returns on CUDA (the interface's contract). No sort: at
K <= 64 over E <= 1024 experts, K picks over registers are cheaper than any
sort, ATen's included. The column order comes from ranking the K picks among
themselves (lane r of a row holds pick r), not from a scan over the experts.

Picks over slots, from 256 experts (and at 128 with K > 4 from 32k tokens):
the K rounds pick over each lane's two largest scores per group (three at
128, four at few tokens, below), not over the whole row, after a few passes
over each lane's registers find those and the largest score left out. A
lane whose slot is picked moves the next one up. The picks are the same as
over the whole row unless a score left out could be picked; then (its key
not below the K-th pick's) the
program redoes the K rounds over its whole rows. On router scores that is a
few percent of programs; on rows with many equal scores, most of them, at
about the cost of both.

Few tokens (an RL generator's decode steps and prefill chunks) take other
launch shapes; the picks and the column order are the same code:
- below 256 experts, up to 2048 tokens: a row across E / 4 lanes (32 at 128
  experts, one row a warp), 4 scores a lane, instead of as few as K lanes
  holding 16 scores each and several rows a warp. Each round's reduction is
  then over 4 registers and a whole-warp `redux`, not 16 registers and a
  partial-warp shuffle tree;
- from 256 experts, up to 1024 tokens, at E * K >= 4096 (512 experts and
  K = 10) or from 192 tokens, and up to 8192 tokens at E * K >= 4096: with
  8 <= K <= 16, slots four deep (each lane's four largest of its 8 or 16);
  other K, rounds over the whole rows. A program is as slow as its slowest
  row: with two slots, K = 10 of 512 experts sends one row in ten to the
  redo (a lane holds three of the picks), so at 16 tokens most launches
  paid for one; with four, about one row in 4000 (a lane holding five of
  the ten). Filling four slots takes four passes over a lane's registers,
  about what four whole-row rounds cost, so below K = 8 the whole rows stay.

## Inputs

Contiguous CUDA fp32 `scores_TE` `[T, E]` with E <= 1024; a contiguous fp32
`expert_bias_E` `[E]` on the same device, or None; 1 <= K <= min(64, E).
`kernels.covers` checks these; other inputs raise `ValueError`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | no atomics, no reductions that round |
| Bitwise with native | on the target below | native's one add, ATen's order of floats, tie-break and column order |
| Batch invariant | yes | a token's picks don't depend on the others (a redo, which does, picks the same) |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The tie-break and column order are ATen's CUDA `topk`'s, which
other torch builds can change. Nothing checks the target at run time.

Verified bitwise against native and the previous kernel on that target
(every id, in order), 11232 runs: every model's (E, K) and (1, 1), (2, 2),
(3, 1), (6, 1), (8, 8), (17, 3), (33, 5), (64, 64), (100, 64), (512, 64),
(1000, 37), (1024, 1), (1024, 64); scores from a sigmoid, on a coarse grid
(ties), in {-1, 0, 1}, from every fp32 bit pattern (NaNs, infinities,
denormals, -0.0), from a set of special values, all equal, and signed zeros;
no bias, a small bias, a rounded one and a bias of special values; T in {1,
2, 3, 15, 16, 17, 129, 4096}, 2 seeds each (4 at T = 1); every model's (E,
K) at T = 65536 and 262144 (sigmoid, coarse grid, bit patterns, special
values; with and without a bias); and past 2^31 scores (E = 512 and 32).

The launch shapes for few tokens: 2400 more runs, every model's (E, K) and
(512, 64), (1000, 37), (1024, 1), (1024, 64), (300, 10), (8, 8), (6, 1),
(17, 3), (100, 64), (2, 2), (3, 1); T in {1, 2, 3, 16, 17, 129, 192, 1024,
2048, 2049}; sigmoid, coarse-grid, {-1, 0, 1}, every-bit-pattern,
special-value and all-equal scores, with and without a bias.

The four-deep slots: 5856 more runs, 0 mismatches. Every model's (E, K)
and (512, 64), (1000, 37), (1024, 1), (1024, 64), (300, 10), (8, 8), (6, 1),
(17, 3), (100, 64), (2, 2), (3, 1), T in {1, 2, 3, 16, 17, 64, 129, 191,
192, 256, 1024, 1025, 2048, 4096, 8192, 8193} (3840 runs, 936 of them four
deep, under a wider rule); then under the final rule (256, 8), (256, 10),
(256, 16), (384, 8), (512, 10), (512, 16), (1000, 10), (1024, 8), (1024,
16), (300, 10), (512, 64), (384, 6) at T in {1, 2, 16, 17, 64, 191, 192,
256, 1024, 1025, 2048, 4096, 8192, 8193} (2016 runs, 1080 four deep); all
six score kinds above, with and without a bias.

`tests/test_moe_router_topk.py` checks each claim at the test cases (special
values included) and every model at 4096 tokens, and that uncovered inputs
raise.

## Performance

`python benchmarks/bench.py moe_router_topk` on GB300, microseconds
(forward only; the ids have no gradient), the median of three runs:

| Tokens | Models | Dims | native | torch.compile | triton | vs compile | vs native |
|---|---|---|---|---|---|---|---|
| 4k | DeepSeek V3 16B (+2) | E=64 K=6 | 23.0 | 8.7 | 8.7 | 1.00x | 0.38x |
| 4k | DeepSeek V4 deepseek_v4_flash | E=256 K=6 | 55.8 | 8.7 | 8.7 | 1.00x | 0.16x |
| 4k | DeepSeek V4 deepseek_v4_pro | E=384 K=6 | 82.4 | 10.7 | 10.1 | 0.94x | 0.12x |
| 4k | gpt-oss 20b | E=32 K=4 | 12.8 | 8.7 | 6.7 | 0.76x | 0.52x |
| 4k | gpt-oss 120b | E=128 K=4 | 28.5 | 8.7 | 8.7 | 1.00x | 0.31x |
| 4k | Inkling 2 2-small (+1) | E=384 K=8 | 84.5 | 10.7 | 10.7 | 1.00x | 0.13x |
| 4k | Inkling 2 2-mini | E=128 K=8 | 33.3 | 8.7 | 8.7 | 1.00x | 0.26x |
| 4k | Muse Spark 816B-A42B | E=256 K=8 | 55.8 | 10.2 | 9.8 | 0.97x | 0.18x |
| 4k | Qwen3 30B-A3B (+1) | E=128 K=8 | 29.2 | 8.7 | 8.7 | 1.00x | 0.30x |
| 4k | Qwen3.5 35B-A3B (+3) | E=256 K=8 | 51.7 | 8.7 | 8.7 | 1.00x | 0.17x |
| 4k | Qwen3.5 397B-A17B (+2) | E=512 K=10 | 117.7 | 12.8 | 12.8 | 1.00x | 0.11x |
| 64k | DeepSeek V3 16B (+2) | E=64 K=6 | 203.3 | 25.1 | 17.1 | 0.68x | 0.08x |
| 64k | DeepSeek V4 deepseek_v4_flash | E=256 K=6 | 735.9 | 37.4 | 35.1 | 0.94x | 0.05x |
| 64k | DeepSeek V4 deepseek_v4_pro | E=384 K=6 | 1190.4 | 53.8 | 42.5 | 0.79x | 0.04x |
| 64k | gpt-oss 20b | E=32 K=4 | 115.2 | 12.8 | 10.7 | 0.84x | 0.09x |
| 64k | gpt-oss 120b | E=128 K=4 | 342.5 | 18.9 | 18.9 | 1.00x | 0.06x |
| 64k | Inkling 2 2-small (+1) | E=384 K=8 | 1202.7 | 66.0 | 47.1 | 0.71x | 0.04x |
| 64k | Inkling 2 2-mini | E=128 K=8 | 373.2 | 39.4 | 26.8 | 0.68x | 0.07x |
| 64k | Muse Spark 816B-A42B | E=256 K=8 | 743.9 | 45.6 | 38.4 | 0.84x | 0.05x |
| 64k | Qwen3 30B-A3B (+1) | E=128 K=8 | 352.8 | 27.1 | 26.5 | 0.98x | 0.08x |
| 64k | Qwen3.5 35B-A3B (+3) | E=256 K=8 | 703.0 | 45.6 | 37.4 | 0.82x | 0.05x |
| 64k | Qwen3.5 397B-A17B (+2) | E=512 K=10 | 1570.3 | 98.8 | 64.1 | 0.65x | 0.04x |

RL generator shapes (forward under inference mode): bench.py's times fall
on its 2 us steps (6.7 and 8.7 us at 16 to 1024 tokens, for every backend
with one kernel), so these are each call's kernel time from the CUDA
profiler (CUPTI), the median of 20 calls with L2 flushed before each,
microseconds, the previous launch shapes (the mean of runs before and after
on the same GPU) -> these (torch.compile):

| Models | Dims | 16 tokens | 64 tokens | 256 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|---|---|---|
| DeepSeek V3 16B | E=64 K=6 | 2.71 -> 2.27 (1.98) | 2.66 -> 2.34 (5.20) | 2.70 -> 2.30 (2.02) | 2.90 -> 2.48 (2.21) | 2.89 -> 2.62 (3.10) |
| DeepSeek V4 deepseek_v4_flash | E=256 K=6 | 2.26 -> 2.27 (2.40) | 2.44 -> 2.46 (2.27) | 2.57 -> 2.50 (2.43) | 2.90 -> 2.75 (2.66) | 3.33 -> 3.34 (3.39) |
| DeepSeek V4 deepseek_v4_pro | E=384 K=6 | 2.18 -> 2.16 (2.43) | 2.40 -> 2.38 (2.62) | 2.94 -> 2.58 (2.61) | 3.32 -> 3.14 (3.15) | 4.16 -> 4.22 (4.32) |
| gpt-oss 20b | E=32 K=4 | 2.07 -> 1.97 (1.76) | 2.38 -> 2.46 (2.70) | 2.55 -> 2.50 (2.05) | 2.56 -> 2.46 (5.44) | 2.62 -> 2.53 (2.46) |
| gpt-oss 120b | E=128 K=4 | 2.87 -> 2.19 (2.14) | 2.86 -> 2.21 (2.18) | 2.99 -> 2.21 (2.14) | 3.06 -> 2.27 (2.21) | 3.11 -> 2.72 (2.62) |
| Inkling 2 2-small | E=384 K=8 | 2.24 -> 2.24 (2.62) | 2.98 -> 2.98 (2.85) | 3.31 -> 2.77 (2.77) | 3.73 -> 3.42 (3.49) | 4.66 -> 4.74 (5.12) |
| Inkling 2 2-mini | E=128 K=8 | 3.27 -> 2.27 (2.34) | 3.48 -> 2.43 (2.37) | 3.46 -> 2.46 (2.40) | 3.54 -> 2.65 (2.48) | 3.62 -> 3.12 (2.93) |
| Muse Spark 816B-A42B | E=256 K=8 | 2.27 -> 2.18 (2.30) | 2.70 -> 2.72 (2.37) | 2.82 -> 2.62 (2.56) | 3.20 -> 2.96 (2.88) | 3.73 -> 3.78 (3.78) |
| Qwen3 30B-A3B | E=128 K=8 | 3.30 -> 2.43 (2.34) | 3.43 -> 2.50 (2.26) | 3.45 -> 2.43 (2.37) | 3.46 -> 2.53 (2.43) | 3.55 -> 3.04 (2.91) |
| Qwen3.5 35B-A3B | E=256 K=8 | 2.27 -> 2.37 (2.40) | 2.70 -> 2.70 (2.37) | 2.86 -> 2.59 (2.53) | 3.13 -> 2.88 (2.85) | 3.63 -> 3.65 (3.74) |
| Qwen3.5 397B-A17B | E=512 K=10 | 3.78 -> 3.14 (3.04) | 3.79 -> 3.17 (3.17) | 3.97 -> 3.17 (3.17) | 4.70 -> 4.19 (4.26) | 6.58 -> 6.61 (6.50) |

At 16 to 8192 tokens (66 cases), 0.91x the previous kernel time (geomean;
0.69x at best, at 128 experts) and 0.97x torch.compile's (the previous
1.07x). From 4096 tokens the launch shapes and times are the previous ones.

Over the 44 cases (4k to 256k tokens), triton against native: geomean 0.09x
(worst 0.52x, gpt-oss 20b at 4k). Against torch.compile: geomean 0.86x,
worst 1.04x (gpt-oss 120b, E = 128 K = 4, at 256k tokens); from 256 experts
and 64k tokens it takes 0.65x to 0.94x of compile's time. The other cases
at 1.00x are ties at the timer's 2 us steps at 4k and 16k tokens.
torch.compile decomposes the top-k into rounds over the whole row (each a
max, then its first index) and returns the experts in another column order on
random scores (not bitwise); the slots cut the work per round from
256 experts.

### Four-deep slots at few tokens

Main's launch shapes, these, main's again, on one GPU; torch.compile and
native from the same job. Forward kernel time (`bench.py --regime rl`'s
`fwd_kernel_us`: CUPTI over a CUDA-graph replay, L2 flushed), microseconds,
main -> these (torch.compile):

| Models | Dims | 16 tokens | 64 tokens | 256 tokens | 1024 tokens | 2048 tokens | 8192 tokens |
|---|---|---|---|---|---|---|---|
| Qwen3.5 397B-A17B | E=512 K=10 | 3.01 -> 2.62 (2.87) | 3.23 -> 2.67 (3.07) | 3.21 -> 2.83 (3.19) | 4.34 -> 3.56 (4.38) | 6.53 -> 5.00 (6.61) | 12.07 -> 11.86 (14.80) |

Every model at 16 to 8192 tokens (66 cases): the 12 with four-deep slots
(E = 512 and K = 10 at every count; E = 256 and 384 with K = 8 at 256 and
1024 tokens) 0.77x to 0.99x main's kernel time; the other 54 run main's
code (0.99x to 1.01x). At 4k, 16k and 64k tokens (kernel time, forward
only): E = 512 and K = 10 at 4k 8.42 -> 7.14 us (0.85x); the other 32
cases run main's code (0.99x to 1.02x).
