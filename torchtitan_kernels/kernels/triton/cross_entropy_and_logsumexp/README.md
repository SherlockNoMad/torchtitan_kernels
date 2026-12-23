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
  outputs, and `ce`'s sum over tokens in the order of ATen's sum. On rows
  that start 16-byte aligned (V % 4 == 0 and aligned logits: every model
  but Inkling2) the same loads also give the softmax's row sum in the order
  of native's softmax, which the forward saves for the backward, when
  autograd records the call (a forward under `no_grad` or inference mode
  skips it). That second read of a row loads with `evict_first`, which
  leaves more of L2 to rows still between their two reads.
  - Many rows (more than 608 on GB300, or V <= 130560 but for the case
    below): a program per row reads the row twice (`amax`, then the sums),
    and ATen sums `ce`.
  - Few rows that native doesn't split (V <= 130560 on GB300, below 80
    rows: where V (100 - T) >= 5 x 2^19), in a forward without the
    softmax's sum: two kernels. The first takes partial `amax`es as below;
    the second splits each row's 512 lanes over P programs (16, or 32 up
    to 8 rows).
    The last log2(P) steps of native's halving trees (over the lanes' y,
    then over x's low bits) are the ones between programs, so each program
    holds the lanes whose sums meet before them: it adds their 4-vectors in
    order, all of the row's chunks unrolled so the loads issue ahead of the
    sums, and closes their trees. The grid's last program to finish (one
    counter, which the first kernel zeroes) adds each row's partials by
    those last steps, writes every row's outputs and sums `ce` over tokens
    from registers.
  - Fewer rows, which native's reduction splits over `ctas` programs per
    row: two kernels. The first takes each program's `amax` over a slice of
    the row (and keeps it in L2: `evict_last`); the second adds each
    program's partial of logsumexp's sum, the row's last program to finish
    adds the partials and writes the row's outputs, and the last row to
    finish sums `ce` over tokens. Their halving trees are written out, so a
    program of 4 or 8 warps adds in the order of native's 16.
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
- `ce`'s sum over tokens (T up to 608 here): ATen's one-CTA sum, 2^k
  threads, each adding its values (below 128 values) or its 4-vectors'
  elements into 4 accumulators (from 128) in order, then a halving tree.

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
| Deterministic | yes | fixed launch shapes for a given T and GPU; the atomics only count arrivals; the sum over tokens is ATen's reduction or its order |
| Bitwise with native | on the target below | native's generic-reduction and softmax orders, and the same sum over tokens |
| Batch invariant | no | ce sums over tokens, and native splits logsumexp's rows differently by T |

Target: GB300 (sm_103, 152 SMs, 2048 threads per SM) with torch
2.17.0.dev20261215+cu132 and Triton 3.9.0. Native's order belongs to torch's
reduction and softmax kernels and the compiler they are built with; how its
reduction splits a row depends on the SM count and threads per SM, which
`_reduction_config` reads from the device. Other torch builds or GPUs can
change the order. Nothing checks the target at run time.

Verified bitwise against native on that target (both outputs and the
gradient, byte for byte; each forward with and without the saved softmax
sum, which, with the saved lse and max (up to a NaN max's payload), also
matches main's kernels), with an eighth of the labels ignored:
- every model's V (bf16, or fp32 for the models with fp32 logits) at T = 1
  to 20, 24, 31, 32, 33, 37, 38, 63, 64 and 16384 (2 seeds); V = 248320,
  163840, 102400 and 201088 (bf16), 202048 and 200058 (fp32) at T in {100,
  127, 128, 129, 200, 255, 256, 300, 304, 305, 600, 608, 609, 1024, 4096};
  T = 65536 (T x V past 2^31) at V = 163840, 248320 and 102400 (bf16) and
  202048 (fp32), 2 seeds; bf16 rows of V = 16384, 16387, 20000, 130560,
  130564 and 262144 at T in {1, 5, 16, 17, 64};
- the gradient at V = 248320, 163840 and 128256 (bf16), 202048 and 200058
  (fp32), T in {1, 5, 16, 17, 64, 256, 609};
- fp32 chunk views starting 1, 2 or 3 elements past a 16-byte boundary at
  V = 202048, 200058 and 16387, T in {1, 2, 17, 256, 609} (the gradient too
  at offset 1, V = 200058, T in {2, 17, 256});
- rows with +inf, -inf or NaN logits and rows of all -inf, labeled (NaN ce)
  and ignored, every label ignored, and rows of +0 and -0, at T in {8, 9,
  16, 17, 33, 64, 100, 256, 609} for V = 248320, 163840 and 128256 (bf16),
  202048 and 200058 (fp32);
- the forward on and past the lane split (inference mode and `no_grad`, 2
  seeds) at every T from 1 to 100 and T = 101 to 297 in steps of 7, 608,
  609 and 1024, for V = 129280, 128256, 102400, 130560, 130559, 100002,
  65539, 50001, 33333 (bf16) and 129280 (fp32); fp32 chunk views 1 to 3
  elements past a 16-byte boundary at V = 100002; the non-finite rows
  above, every label ignored, and rows of +-3e38 at T = 1, 2, 5, 8, 9, 16,
  17, 31 to 33, 63 to 65, 95, 96, 100 and every multiple of 11; outputs
  replayed from CUDA graphs captured on a fresh stream and on a used one;
  the gradient (autograd, which keeps a program per row) at T in {1, 5, 9,
  16, 17, 64, 95}.

`tests/test_cross_entropy_and_logsumexp.py` checks each claim at the test
cases and every model at 4096 tokens, the non-finite rows (NaN payloads
included) on each forward path, also under `no_grad` and inference mode,
and the label assert.

## Performance

`python benchmarks/bench.py cross_entropy_and_logsumexp` on GB300,
microseconds at 16k tokens (native and `torch.compile` from a separate run
on another GPU of the same host). bench times the forward on detached
inputs, a call autograd doesn't record, so the triton forward skips the
softmax's sum there:

| Model | V | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Llama 3 8B | 128256 | 11791.8 / 16570.7 | 1365.3 / 4315.6 | 955.2 / 2003.3 |
| Qwen3 32B | 151936 | 14214.9 / 19597.0 | 1553.5 / 5042.8 | 1158.7 / 2380.2 |
| Qwen3.5 397B-A17B | 248320 | 22997.1 / 31849.5 | 2492.0 / 7990.9 | 2184.0 / 3813.6 |
| DeepSeek-V3 16B | 102400 | 9433.1 / 13233.0 | 911.0 / 3224.1 | 760.3 / 1567.5 |
| DeepSeek-V3 671B | 129280 | 11862.0 / 16734.5 | 1382.9 / 4357.5 | 967.4 / 2004.4 |
| GPT-OSS 120b | 201088 | 18720.7 / 25815.6 | 2010.7 / 6676.4 | 1663.5 / 3129.7 |
| Kimi K3.1 Kimi-K3.1-Pro | 163840 | 15285.5 / 21064.7 | 1488.3 / 5231.5 | 1256.3 / 2506.5 |
| Muse Glimmer 30B (+1), fp32 | 202048 | 16123.8 / 23297.5 | 3709.8 / 9368.8 | 3408.9 / 4122.8 |
| Inkling2 2-small, fp32 | 200058 | 16111.9 / 23177.7 | 4000.7 / 9421.8 | 3891.2 / 7101.1 |

Over every model at 4k to 64k tokens, 27 cases (native ran out of memory at
64k for GPT-OSS and Qwen3.5):
- forward: 4.0x to 12.8x native's speed (geomean 9.19x over the 25 cases
  native ran), and 0.83x `torch.compile`'s time (geomean; 0.70x to 0.99x).
  Against main's kernels (A/B/A on one GPU) it takes 0.94x to 1.00x the
  time (geomean 0.971x) without autograd. A forward autograd records saves
  the softmax's sum, as main's always did: at these row counts it compiles
  to main's kernel (the same PTX) and takes main's time (0.999x to
  1.001x at 4k to 64k tokens, V = 248320, 163840, 128256 and 202048);
- backward: 3.2x to 8.4x native's speed (geomean 7.10x), and 0.49x
  `torch.compile`'s time (geomean; 0.41x to 0.76x); main's kernel.
  Inkling2's rows are unaligned (V % 4 != 0), so its backward recomputes
  the softmax sum.

At the RL generator's counts (`--regime rl`: 16 to 8192 tokens, the
forward under inference mode) the forward's kernels take 0.75x
`torch.compile`'s time (CUPTI, geomean over the 54 cases; 0.43x to 1.06x,
the two losses Inkling2's unaligned fp32 rows at 1024 and 2048 tokens);
before the lane split below they took 0.80x (up to 1.64x). At the two
largest vocabularies, microseconds (an earlier main / triton /
`torch.compile`, bench's gpu_us):

| Tokens | Kimi K3.1, V = 163840 | Qwen3.5 397B-A17B, V = 248320 |
|---|---|---|
| 16 | 31.3 / 15.6 / 23.3 | 41.5 / 17.1 / 23.9 |
| 64 | 41.5 / 23.2 / 26.6 | 52.1 / 27.3 / 35.5 |
| 256 | 81.0 / 50.0 / 85.5 | 118.3 / 70.3 / 74.6 |
| 1024 | 125.7 / 124.0 / 161.4 | 189.4 / 187.6 / 229.2 |

Below about 256 tokens bench's times move in steps of about 2 us. The
kernels' own times (CUPTI: the sum of a call's kernels, L2 flushed before
each call, mean of 50 calls, main measured before and after triton on the
same GPU), microseconds. Main saves the softmax's sum either way; the
triton forward without autograd and with it (the sum saved):

| Tokens | V | main | triton | triton, autograd | `torch.compile` |
|---|---|---|---|---|---|
| 16 | 163840 | 26.1 | 9.1 | 22.8 | 13.9 |
| 64 | 163840 | 33.0 | 14.3 | 28.6 | 17.5 |
| 256 | 163840 | 74.1 | 45.0 | 67.5 | 79.0 |
| 16 | 248320 | 33.8 | 9.8 | 30.2 | 16.7 |
| 64 | 248320 | 46.0 | 19.6 | 40.7 | 26.6 |
| 256 | 248320 | 110.9 | 64.5 | 103.7 | 69.4 |
| 64 | 202048, fp32 | 47.5 | 25.5 | 44.2 | 31.3 |

Below 609 rows of V > 130560 native's reduction splits each row over
`ctas` programs (31 at 16 rows, 10 at 64, 3 at 256). There main ran five
kernels: the partial maxes, the partial sums, one combining each row's
partials, the softmax's sum (a program per row, another read of each row)
and ATen's sum of `ce` over tokens. Now the partial-sum kernel's last
program per row combines the row's partials and writes its outputs, and
the last row to finish sums `ce` (the first kernel zeroes the counters):
two kernels, and a third, the softmax's sum, under autograd.

Rows of V <= 130560, which native never splits: a program per row left most
SMs idle at few rows (16 programs at 16 rows), and `torch.compile` was
faster at 16 and 64 rows of V = 128256 and 129280. Below 80 rows (where
V (100 - T) >= 5 x 2^19) a forward without the softmax's sum now splits
each row's lanes over 16 or 32 programs. Microseconds, A/B/A on one GPU
(main before and after): the kernels' time (CUPTI, L2 flushed before each
call, mean of 50), and the time per call of 100 calls back to back in one
CUDA graph (captured on a fresh stream; on a stream the op already ran on
it is within 0.4 us):

| Tokens | V | main | triton | `torch.compile` | graph: main | triton | `torch.compile` |
|---|---|---|---|---|---|---|---|
| 16 | 128256 | 17.7 | 8.1 | 11.7 | 13.6 | 6.5 | 8.8 |
| 16 | 129280 | 18.0 | 8.2 | 11.0 | 13.4 | 6.7 | 8.8 |
| 16 | 102400 | 15.1 | 7.9 | 15.8 | 11.0 | 6.3 | 11.2 |
| 64 | 128256 | 18.6 | 13.5 | 16.9 | 13.6 | 10.0 | 13.3 |
| 64 | 129280 | 19.0 | 13.9 | 17.6 | 13.7 | 10.4 | 13.3 |
| 64 | 102400 | 15.8 | 11.9 | 23.9 | 11.2 | 9.2 | 21.0 |

At 1 to 79 rows of these vocabularies, and of V = 32768 to 81920 inside
the bound, the split takes 0.4x to 0.9x main's kernel time and 0.4x to
0.93x its time back to back; past the bound, where back to back a program
per row wins or ties, the forward launches main's kernel. Each call
launches two kernels, as main's (its own and ATen's sum of `ce`), and
needs no memset in a CUDA graph (the first kernel zeroes the counter);
the host time per call rises from about 69 to 90 us, as on the rows
native splits.

The label assert costs nothing measurable: against the same launches with
`debug=False`, the forward kernels take 0.98x to 1.02x the time (V = 163840
and 248320 at 16, 64, 256 and 16k tokens, with and without autograd;
202048 fp32 at 64 tokens; 200058 fp32 at 16). The unaligned kernel
launches with at most 32 registers: with the assert's code ptxas otherwise
takes up to 37, which leaves three programs per SM instead of four and runs
10% slower at V = 200058.
