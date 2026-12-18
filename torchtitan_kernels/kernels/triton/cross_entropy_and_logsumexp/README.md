# kernels/triton/cross_entropy_and_logsumexp

The `triton` backend of
[`interfaces.cross_entropy_and_logsumexp`](../../../interfaces/cross_entropy_and_logsumexp.py):
hand-written Triton kernels (`kernels.py`) for the summed cross-entropy and
per-token logsumexp of the fp32-upcast logits, run as custom ops by a
`TritonOp` (`__init__.py`).

Native upcasts the logits to fp32 (a copy for bf16 logits) and runs
`torch.logsumexp`: `amax`, a `[T, V]` `exp(x - max)` tensor and ATen's
generic sum over it, then the label gather and the per-token outputs. Its
backward runs a softmax over the logits (another `[T, V]` pass), multiplies
it by lse's gradient, adds the gather's `[T, V]` gradient, and (bf16 logits)
casts. These kernels read the logits twice in the forward and once in the
backward:

- Forward: per row, `amax` (taken in the logits' dtype, then upcast: the
  same max), then logsumexp's sum of `exp(x - m')` (`m'`: the max, or 0
  where it is infinite) in the order of native's generic
  reduction, then `lse`, the label's logit and the per-token `ce` and `lse`
  outputs; ATen sums `ce` over tokens, as native does. On rows that start
  16-byte aligned (V % 4 == 0 and aligned logits: every model but Inkling2)
  the same loads also give the softmax's row sum in the order of native's
  softmax, which the forward saves. That second read of a row loads with
  `evict_first`, which leaves more of L2 to rows still between their two
  reads.
- Backward: elementwise, `div.rn(exp(x - max), softmax_sum) * G` plus
  `0 + -g_ce` at the label (`G`: lse's gradient, zeroed where lse isn't
  finite, as native's logsumexp backward does). The label's term is native's
  gather backward, a scatter-add into zeros: ATen's atomic add flushes a
  denormal `-g_ce` to zero, and under deterministic algorithms index_put's
  plain add keeps it, so the kernels do the same in each mode. On unaligned
  rows a program per row first recomputes the softmax's row sum.

The orders, which `kernels.py`'s docstring spells out:
- logsumexp's sum: 512 lanes per program, 4 accumulators per lane over the
  4-vectors at stride 512 vectors, a row split over `ctas` programs while T
  rows don't fill the GPU; lanes, then programs, combine by halving trees.
  Native's reduction picks the block shape and `ctas` from T, V, the SM count
  and the threads per SM (`_reduction_config`, which mirrors it): on GB300,
  at T <= 608 rows of V > 130560 split over up to 32 programs.
- The softmax's sum: 1024 lanes, each chaining its 4-vectors at stride 1024
  vectors, then the leftover elements at stride 1024; halving trees within
  each warp and over the 32 warps.

The max is NaN-propagating, as `amax`. The softmax's own max ignores NaNs,
but differs from `amax` only on rows whose softmax is NaN everywhere either
way (a NaN logit, or every logit -inf). Each label is device-asserted to be
in [0, V) or the ignore index before the forward reads it, as native's gather
asserts (and as Inductor compiles indirect indexing): an out-of-range label
stops the program with a device-side assert instead of reading another row.

## Inputs

Contiguous bf16 or fp32 `pred_TV` `[T, V]` (any T >= 1, 16384 <= V <=
262144: native's softmax takes other kernels for shorter rows, and longer
ones split over more than 32 programs) and int64 `labels_T` `[T]`. fp32
logits may start anywhere (a chunk view of a larger tensor).
`kernels.covers` checks these; the interface runs native on other inputs (no
model's): native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes for a given T and GPU, no atomics; the sum over tokens is ATen's reduction |
| Bitwise with native | on the target below | native's generic-reduction and softmax orders, and the same sum over tokens |
| Batch invariant | no | ce sums over tokens, and native splits logsumexp's rows differently by T |

Target: GB300 (sm_103, 152 SMs, 2048 threads per SM) with torch
2.17.0.dev20261215+cu132 and Triton 3.9.0. Native's order belongs to torch's
reduction and softmax kernels and the compiler they are built with; how its
reduction splits a row depends on the SM count and threads per SM, which
`_reduction_config` reads from the device. Other torch builds or GPUs can
change the order. Nothing checks the target at run time.

Verified bitwise against native on that target (both outputs and the
gradient, byte for byte):
- every model's V (bf16, or fp32 for the models with fp32 logits) at T in
  {1, 17, 608, 609, 4096}, 8 seeds each, and at T in {2, 3, 4, 5, 8, 15, 16,
  31, 33, 600, 616}, 2 seeds each (one program or several per row);
- fp32 chunk views starting mid-vector (V = 200058, 202048, 16387), and
  V = 16384 and 16387;
- rows with +inf, -inf or NaN logits and rows of all -inf, labeled (NaN ce)
  and ignored, NaN payloads included; rows whose max is +0 or -0, and NaN
  logits with other payloads (negative, or quiet with payload bits);
- T = 65536 (T x V past 2^31) at V = 163840, 102400 and 248320 (bf16) and
  202048 (fp32), forward only, and T = 16384 with the gradient at V =
  163840 and 201088.

`tests/test_cross_entropy_and_logsumexp.py` checks each claim at the test
cases and every model at 4096 tokens, the non-finite rows on each forward
path, and the label assert.

## Performance

`python benchmarks/bench.py cross_entropy_and_logsumexp` on GB300,
microseconds at 16k tokens:

| Model | V | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Llama 3 8B | 128256 | 11801.8 / 16586.2 | 1367.7 / 4316.4 | 990.2 / 2148.1 |
| Qwen3 32B | 151936 | 14235.7 / 19593.0 | 1554.5 / 5070.7 | 1195.5 / 2553.9 |
| Qwen3.5 397B-A17B | 248320 | 23023.8 / 31875.3 | 2484.4 / 7996.0 | 2223.0 / 4092.9 |
| DeepSeek-V3 16B | 102400 | 9437.8 / 13239.6 | 910.5 / 3230.0 | 781.2 / 1683.2 |
| DeepSeek-V3 671B | 129280 | 11861.0 / 16737.0 | 1390.2 / 4360.2 | 1008.9 / 2151.8 |
| GPT-OSS 120b | 201088 | 18723.1 / 25794.0 | 2002.6 / 6683.1 | 1745.9 / 3357.9 |
| Kimi K3.1 Kimi-K3.1-Pro | 163840 | 15290.6 / 21059.5 | 1489.3 / 5205.0 | 1281.2 / 2695.4 |
| Muse Glimmer 30B (+1), fp32 | 202048 | 16122.7 / 23302.0 | 3715.3 / 9369.3 | 3474.0 / 4081.5 |
| Inkling2 2-small, fp32 | 200058 | 16016.0 / 23177.5 | 3985.9 / 9426.0 | 3891.3 / 7099.3 |

Over every model at 4k to 64k tokens, 27 cases (at 256k `torch.compile`
ran out of memory for every model, and native at 64k for GPT-OSS and
Qwen3.5):
- forward: 3.9x to 12.5x native's speed (geomean 8.93x over the 25 cases
  native ran), and 0.85x `torch.compile`'s time (geomean; 0.72x to 0.99x);
- backward: 3.2x to 7.9x native's speed (geomean 6.73x), and 0.52x
  `torch.compile`'s time (geomean; 0.41x to 0.76x). Inkling2's rows are
  unaligned (V % 4 != 0), so its backward recomputes the softmax sum.

The label assert costs nothing: against the same launches with
`debug=False`, the forward kernels take 0.97x to 1.01x the time (V = 128256,
163840, 248320, 202048 and 200058 at 16k tokens, 102400 at 64k, 200058 at
4k, 16387 bf16 at 16k, and the split path at T = 256). The unaligned kernel
launches with at most 32 registers: with the assert's code ptxas otherwise
takes up to 37, which leaves three programs per SM instead of four and runs
10% slower at V = 200058.
