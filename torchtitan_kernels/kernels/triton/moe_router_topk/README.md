# kernels/triton/moe_router_topk

The `triton` backend of
[`interfaces.moe_router_topk`](../../../interfaces/moe_router_topk.py): a
hand-written Triton kernel (`kernels.py`) for the MoE router's expert
selection, `topk(scores + bias, K, sorted=False)`, run as a custom op by a
`TritonOp` (`__init__.py`). It is forward only: the ids carry no gradient,
and the wrapper detaches its inputs.

Native adds the bias in one kernel and runs ATen's radix-select `topk` in
another, one block per token, a few passes over each row. This kernel takes about
1024 scores per program (one warp from 256 experts), reads each score once, adds the bias (one fp32 add, as
native's) and picks the K largest, one at a time, over the row in
registers. The K-th key splits the K ids: those above it go first in
ascending id, then those equal to it in ascending id.

Every comparison is on a key that orders the floats as ATen's radix-select
`topk` does: -0 below +0, NaN above everything, equal only for equal bits;
a pick is the largest key, then its first index (two plain reductions), so
ties go to the smaller index. That and the column order are what
`topk(sorted=False)` returns on CUDA (the interface's contract). No sort: at
K <= 64 over E <= 1024 experts, K picks over a row in registers are cheaper
than any sort, ATen's included. The column order comes from ranking the K
picks among themselves, not from a scan over the experts.

## Inputs

Contiguous CUDA fp32 `scores_TE` `[T, E]` with E <= 1024; a contiguous fp32
`expert_bias_E` `[E]` on the same device, or None; 1 <= K <= min(64, E).
`kernels.covers` checks these; other inputs raise `ValueError`.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | no atomics, no reductions that round |
| Bitwise with native | on the target below | native's one add, ATen's order of floats, tie-break and column order |
| Batch invariant | yes | each token is computed alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The tie-break and column order are ATen's CUDA `topk`'s, which
other torch builds can change. Nothing checks the target at run time.

Verified bitwise against native on that target (every id, in order), 3462
runs: every model's (E, K) and (1, 1), (2, 2), (3, 1), (1024, 64), (1000,
37), (100, 64), (64, 64); scores from a sigmoid, on a coarse grid (ties), in
{-1, 0, 1}, from every fp32 bit pattern (NaNs, infinities, denormals, -0.0),
from a set of special values, and all equal; no bias, a small bias and a
bias of special values; T in {1, 2, 3, 17, 129, 4096}, 2 seeds each; and
three models at T = 65536 and 262144.

`tests/test_moe_router_topk.py` checks each claim at the test cases (special
values included) and every model at 4096 tokens, and that uncovered inputs
raise.

## Performance

`python benchmarks/bench.py moe_router_topk` on GB300, microseconds
(forward only; the ids have no gradient):

| Tokens | Models | Dims | native | torch.compile | triton | vs compile | vs native |
|---|---|---|---|---|---|---|---|
| 4k | DeepSeek V3 16B (+2) | E=64 K=6 | 23.1 | 8.4 | 7.7 | 0.92x | 0.33x |
| 4k | DeepSeek V4 deepseek_v4_flash | E=256 K=6 | 55.8 | 8.7 | 11.0 | 1.26x | 0.20x |
| 4k | DeepSeek V4 deepseek_v4_pro | E=384 K=6 | 82.4 | 10.8 | 13.0 | 1.21x | 0.16x |
| 4k | gpt-oss 20b | E=32 K=4 | 12.8 | 8.7 | 7.2 | 0.83x | 0.56x |
| 4k | gpt-oss 120b | E=128 K=4 | 28.3 | 8.7 | 8.9 | 1.02x | 0.31x |
| 4k | Inkling 2 2-small (+1) | E=384 K=8 | 84.5 | 12.6 | 13.1 | 1.04x | 0.15x |
| 4k | Inkling 2 2-mini | E=128 K=8 | 33.3 | 8.7 | 9.0 | 1.03x | 0.27x |
| 4k | Muse Spark 816B-A42B | E=256 K=8 | 55.8 | 10.2 | 11.0 | 1.08x | 0.20x |
| 4k | Qwen3 30B-A3B (+1) | E=128 K=8 | 29.2 | 8.7 | 9.0 | 1.03x | 0.31x |
| 4k | Qwen3.5 35B-A3B (+3) | E=256 K=8 | 51.7 | 8.7 | 11.0 | 1.26x | 0.21x |
| 4k | Qwen3.5 397B-A17B (+2) | E=512 K=10 | 117.2 | 12.8 | 15.4 | 1.20x | 0.13x |
| 64k | DeepSeek V3 16B (+2) | E=64 K=6 | 203.3 | 24.9 | 21.2 | 0.85x | 0.10x |
| 64k | DeepSeek V4 deepseek_v4_flash | E=256 K=6 | 736.2 | 39.4 | 45.4 | 1.15x | 0.06x |
| 64k | DeepSeek V4 deepseek_v4_pro | E=384 K=6 | 1190.4 | 53.8 | 66.2 | 1.23x | 0.06x |
| 64k | gpt-oss 20b | E=32 K=4 | 115.2 | 12.8 | 13.0 | 1.02x | 0.11x |
| 64k | gpt-oss 120b | E=128 K=4 | 342.5 | 18.9 | 21.8 | 1.15x | 0.06x |
| 64k | Inkling 2 2-small (+1) | E=384 K=8 | 1202.7 | 66.0 | 82.6 | 1.25x | 0.07x |
| 64k | Inkling 2 2-mini | E=128 K=8 | 373.2 | 39.4 | 33.5 | 0.85x | 0.09x |
| 64k | Muse Spark 816B-A42B | E=256 K=8 | 743.9 | 44.9 | 54.0 | 1.20x | 0.07x |
| 64k | Qwen3 30B-A3B (+1) | E=128 K=8 | 352.5 | 27.1 | 31.5 | 1.16x | 0.09x |
| 64k | Qwen3.5 35B-A3B (+3) | E=256 K=8 | 703.0 | 45.6 | 53.9 | 1.18x | 0.08x |
| 64k | Qwen3.5 397B-A17B (+2) | E=512 K=10 | 1572.6 | 98.8 | 117.4 | 1.19x | 0.07x |

Over the 44 cases (4k to 256k tokens), triton against native: geomean 0.11x
(worst 0.56x, gpt-oss 20b at 4k). Against torch.compile: geomean 1.08x, worst
1.27x; it is ahead at E = 32 and 64 and behind by about 1.2x from E = 128 at
64k tokens and up. torch.compile decomposes the top-k into the same rounds
but returns the experts in another column order on random scores (not
bitwise), and does no ordering work; the K picks' ranking costs about 14% at
E = 256 in a microbenchmark.
