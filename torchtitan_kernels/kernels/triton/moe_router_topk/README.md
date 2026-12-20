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
128), not over the whole row, after a few passes over each lane's registers
find those and the largest score left out. A lane whose slot is picked moves
the next one up. The picks are the same as over the whole row unless a score
left out could be picked; then (its key not below the K-th pick's) the
program redoes the K rounds over its whole rows. On router scores that is a
few percent of programs; on rows with many equal scores, most of them, at
about the cost of both.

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

Over the 44 cases (4k to 256k tokens), triton against native: geomean 0.09x
(worst 0.52x, gpt-oss 20b at 4k). Against torch.compile: geomean 0.86x,
worst 1.04x (gpt-oss 120b, E = 128 K = 4, at 256k tokens); from 256 experts
and 64k tokens it takes 0.65x to 0.94x of compile's time. The other cases
at 1.00x are ties at the timer's 2 us steps at 4k and 16k tokens.
torch.compile decomposes the top-k into rounds over the whole row (each a
max, then its first index) and returns the experts in another column order on
random scores (not bitwise); the slots cut the work per round from
256 experts.
