# kernels/triton/deepseek_v3_group_limited_topk

The `triton` backend of
[`interfaces.deepseek_v3_group_limited_topk`](../../../interfaces/deepseek_v3_group_limited_topk.py):
a hand-written Triton kernel (`kernels.py`) for DeepSeek V3's group-limited
expert selection, run as a custom op by a `TritonOp` (`__init__.py`). It is
forward only: the ids carry no gradient, and the wrapper detaches its inputs.

Native runs the bias add, `topk(2)` per group, the pairs' sum, `topk` over
the groups, a scatter into the group mask, `masked_fill` and the final
`topk`, each its own kernel through `[T, E]` or `[T, G]` intermediates. This
kernel takes two tokens per program, one warp each, reads each score once and
does all of it in registers:

- `s = scores + bias`, one fp32 add, as native's;
- per group, the largest `s` and, without that one element, the next (the
  values `topk(2)` returns); their fp32 sum is the group's score (two values,
  so the order of the add doesn't matter);
- the L best groups by L picks; the other groups' experts become
  -inf;
- the K largest by K picks. The K-th key splits the K ids: those
  above it go first in ascending id, then those equal to it in ascending id.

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
`expert_bias_E` `[E]` on the same device, or None; G dividing E into groups
of 2 to 256 experts; 1 <= L <= min(G, 64); 1 <= K <= min(64, L x E / G).
`kernels.covers` checks these; other inputs raise `ValueError`. The kernel
unrolls its loop over the L picked groups, so L is capped: at L = 512 the
first compile takes about 2 minutes. Models pick 3 or 4.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | no atomics, no reductions that round |
| Bitwise with native | on the target below | native's one add and two-value sum, ATen's order of floats, tie-break and column order |
| Batch invariant | yes | each token is computed alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The tie-break and column order are ATen's CUDA `topk`'s, which
other torch builds can change. Nothing checks the target at run time.

Verified bitwise against native on that target (every id, in order), 2166
runs: both models' (E, G, L, K) and (64, 4, 2, 6), (16, 8, 8, 16), (1024, 4,
1, 64), (6, 3, 1, 1), (6, 3, 3, 6), (512, 2, 2, 64), (96, 12, 5, 13),
(1000, 8, 3, 37); scores from a sigmoid, on a coarse grid (ties), in {-1, 0,
1}, from every fp32 bit pattern (NaNs, infinities, denormals, -0.0), from a
set of special values, and all equal; no bias, a small bias and a bias of
special values; T in {1, 2, 3, 17, 129, 4096}, 2 seeds each; and both models
at T = 65536 and 262144. Two -0.0 in a group, which ATen's sum adds to +0.0
(it starts from +0.0), is the case that needs `(0 + v1) + v2`.

`tests/test_deepseek_v3_group_limited_topk.py` checks each claim at the test
cases (special values included) and every model at 4096 tokens, and that
uncovered inputs raise.

## Performance

`python benchmarks/bench.py deepseek_v3_group_limited_topk` on GB300,
microseconds (forward only; the ids have no gradient):

| Tokens | Model | Dims | native | torch.compile | triton | vs compile | vs native |
|---|---|---|---|---|---|---|---|
| 4k | DeepSeek V3 236B | E=160 G=8 L=3 K=6 | 123.4 | 16.9 | 10.7 | 0.64x | 0.09x |
| 4k | DeepSeek V3 671B | E=256 G=8 L=4 K=8 | 141.1 | 19.3 | 12.8 | 0.66x | 0.09x |
| 16k | DeepSeek V3 236B | E=160 G=8 L=3 K=6 | 412.1 | 29.2 | 21.0 | 0.72x | 0.05x |
| 16k | DeepSeek V3 671B | E=256 G=8 L=4 K=8 | 485.9 | 31.2 | 23.0 | 0.74x | 0.05x |
| 64k | DeepSeek V3 236B | E=160 G=8 L=3 K=6 | 1512.4 | 69.9 | 59.9 | 0.86x | 0.04x |
| 64k | DeepSeek V3 671B | E=256 G=8 L=4 K=8 | 1819.7 | 76.3 | 70.1 | 0.92x | 0.04x |
| 256k | DeepSeek V3 236B | E=160 G=8 L=3 K=6 | 5784.2 | 234.0 | 217.6 | 0.93x | 0.04x |
| 256k | DeepSeek V3 671B | E=256 G=8 L=4 K=8 | 7005.7 | 250.4 | 254.4 | 1.02x | 0.04x |

Over the 8 cases, triton against torch.compile: geomean 0.80x (worst 1.02x,
DeepSeek V3 671B at 256k tokens); against native 0.05x. torch.compile
decomposes the top-k into the same argmax rounds but doesn't reproduce
native's column order (it returns the same experts in another order on
random scores), so it isn't a bitwise alternative.
