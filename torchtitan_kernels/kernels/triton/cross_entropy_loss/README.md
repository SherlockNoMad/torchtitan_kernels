# kernels/triton/cross_entropy_loss

The `triton` backend of
[`interfaces.cross_entropy_loss`](../../../interfaces/cross_entropy_loss.py):
hand-written Triton kernels (`kernels.py`) for the summed cross-entropy of
the fp32-upcast logits, run as custom ops by a `TritonOp` (`__init__.py`).

Native upcasts the logits to fp32 (a copy for bf16 logits), runs log_softmax
over each row into a `[T, V]` fp32 tensor, and nll_loss sums the labeled
tokens' negated log-probs. Its backward writes nll_loss's `[T, V]` gradient,
then log_softmax's backward, then (bf16 logits) a cast. These kernels read
the logits once per direction and write only what's needed:

- Forward: per row, it finds the max, sums `exp(x - max)` in the order of
  native's log_softmax, and writes the max, `log(sum)` and the label's
  log-prob; then the loss is nll_loss's sum of the log-probs over tokens,
  in its order: up to 1024 tokens the kernel's last row to finish adds it,
  past that nll_loss itself runs on the log-probs. Both passes load
  4-vectors from 16-byte boundaries, also on fp32 rows that start
  mid-vector. The max compares the logits in their own dtype (a bf16 orders
  as its fp32 value) with L2's evict_last priority, and the sum reads them
  with evict_first, so it finds them in L2 while the rows in flight fit
  there. The sum loads bf16 logits as int32 pairs (where they are 4-byte
  aligned), one shift or mask per element to fp32. Three kernels, the same
  values:
  - many rows: one program (1024 lanes) per row. The max reads a
    mid-vector row's whole vectors and its < 4 elements at each end.
  - up to 64 bf16 rows of V % 4 == 0 (the RL generator's batches): G
    programs per row, one row each. Each keeps its lanes' slice of the row
    in registers from the max to the sum, so it reads the logits once (at 64
    rows of V = 248320 the registers hold 40 of each lane's 60 vectors, and
    the rest is read again). At up to about 16 rows two threads per lane
    compute the exps, then add them in the lane's order in two steps. A
    row's programs exchange their max through memory, and the grid's last
    program adds every row's 32 warp sums, writes the rows' outputs and adds
    the loss: one launch and a memset.
  - few rows that the small kernel doesn't take (fewer than a quarter of
    the SMs for bf16, a third for fp32), which leave most SMs idle with a
    program per row: 8 programs per row, each holding 128 of native's
    lanes. A row's programs exchange their max through memory (a counter
    per row), then each adds its lanes' sums and stores its 4 warp sums,
    and the row's last program adds the 32.

  The split and small kernels' programs wait on each other, so they are
  cooperative launches: the driver starts the whole grid at once (it must
  fit: the occupancy per SM for the compiled kernel times the SMs), also
  while other kernels, such as collectives on other streams, hold SMs. They
  capture in CUDA graphs.
- Backward: elementwise, `fma(-exp((x - max) - log(sum)), s, g_label)` from
  the saved max and `log(sum)`, as native's log_softmax backward rounds it.

The row sum adds in native's log_softmax order and the loss in nll_loss's,
which `kernels.py`'s docstring spells out:
- 1024 lanes per row; a row whose start in the fp32 logits isn't 16-byte
  aligned (V % 4 != 0, or a chunk view of fp32 logits) first gives one
  element to each lane past its offset.
- Each lane chains `exp(x - max)` over its 4-vectors at stride 1024 vectors,
  then the leftover elements at stride 1024.
- Lanes combine by a halving tree within each warp, then over the 32 warps.
- The loss: nll_loss's block of 32 to 1024 threads (by T), thread i
  subtracting the labeled log-probs of rows i, i + threads, ... from +0,
  then a halving tree over the threads.

The max is the largest non-NaN logit, starting from the lowest finite fp32,
as native's. Each label is device-asserted to be in [0, V) or the ignore
index before the forward reads it, as native's nll_loss asserts (and as
Inductor compiles indirect indexing): an out-of-range label stops the program
with a device-side assert instead of reading another row.

## Inputs

Contiguous bf16 or fp32 `pred_TV` `[T, V]` (any T >= 1, V >= 16384: native's
log_softmax takes other kernels for shorter rows) and int64 `labels_T` `[T]`.
The logits may start anywhere (a chunk view of a larger tensor).
`kernels.covers` checks these; the interface runs native on other inputs (no
model's): native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed reduction orders (the atomics only count arrivals); the sum over tokens is nll_loss's order (in the kernel up to 1024 rows, nll_loss itself past that) |
| Bitwise with native | on the target below | native log_softmax's order, its backward's fma, and the same nll_loss sum over tokens |
| Batch invariant | no | the loss sums over tokens, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's softmax kernels and the compiler they are
built with. Other torch builds or GPUs can change it. Nothing checks the
target at run time.

Verified bitwise against native on that target (byte for byte; the saved
max and `log(sum)` also match main's kernels), with an eighth of the labels
ignored:
- the loss at every model's V (bf16, or fp32 for the models with fp32
  logits) at T = 1 to 20, 24, 31, 32, 33, 40, 45, 46, 48, 63, 64 and 16384
  (2 seeds); at V = 248320, 163840 and 102400 (bf16), 202048 and 200058
  (fp32) at T in {65, 90, 91, 100, 128, 181, 182, 256, 362, 363, 609, 724,
  725, 1023, 1024, 1025, 2048, 4096}; at V = 248320 and 202048 at T = 11599
  and 11600; at T = 65536 for V = 128256 and 248320 (bf16), 202048 and
  200058 (fp32), 2 seeds; and bf16 rows of V = 16384, 16388, 20000, 32768,
  262144 and 300000 at T in {1, 5, 16, 17, 64};
- the loss and gradient at every model's V at T in {1, 5, 16, 17, 33, 64,
  100, 1024, 1025} (bf16) and {1, 16, 17, 609, 1025} (fp32);
- fp32 logits starting 1, 2 or 3 elements past a 16-byte boundary at
  V = 202048, 200058, 16385 and 16387, T in {1, 2, 17, 609, 1025} (the
  gradient too at offsets 1 and 3, V = 202048 and 16387, T in {2, 17,
  609}); bf16 logits starting 1, 3 or 4 elements past one at V = 248320 and
  16387, T in {100, 256, 1025, 4096}, and at V = 248320 (offset 1) and
  163840 (offset 3), T in {1, 3, 17, 64};
- rows with +inf, -inf or NaN logits and rows of all -inf, labeled (NaN
  loss) and ignored, every label ignored, and rows of +0 and -0, at T in
  {8, 9, 16, 17, 33, 64, 100, 256, 1025} for V = 248320, 163840 and 128256
  (bf16), 202048 and 200058 (fp32).

`tests/test_cross_entropy_loss.py` checks each claim at the test cases and
every model at 4096 tokens, the non-finite rows on each kernel (the small
kernel at 17 and 64 bf16 rows, the split kernel at 18 fp32 rows, a program
per row at 256 to 1100), CUDA-graph capture of the cooperative launches,
bf16 logits at an odd address, and the label assert on each kernel.

## Performance

`python benchmarks/bench.py cross_entropy_loss` on GB300, microseconds at
16k tokens (native and `torch.compile` from a separate run on another GPU
of the same host):

| Model | V | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| Llama 3 8B | 128256 | 6802.8 / 8549.6 | 1101.2 / 1633.2 | 953.3 / 1517.4 |
| Qwen3 32B | 151936 | 7990.3 / 10021.3 | 1224.5 / 2083.7 | 1033.7 / 1805.0 |
| Qwen3.5 397B-A17B | 248320 | 13042.2 / 16274.9 | 1952.5 / 3145.5 | 1635.9 / 2870.2 |
| DeepSeek-V3 16B | 102400 | 5419.1 / 6778.5 | 746.4 / 1211.1 | 735.3 / 1174.3 |
| DeepSeek-V3 671B | 129280 | 6894.5 / 8556.8 | 1015.0 / 1725.9 | 966.2 / 1521.2 |
| GPT-OSS 120b | 201088 | 10573.7 / 13223.7 | 1599.2 / 2747.0 | 1283.3 / 2374.8 |
| Kimi K3.1 Kimi-K3.1-Pro | 163840 | 8603.9 / 10782.7 | 1160.8 / 2015.7 | 1041.6 / 1883.2 |
| Muse Glimmer 30B (+1), fp32 | 202048 | 7883.2 / 10676.1 | 1888.1 / 3959.3 | 3207.9 / 3842.9 |
| Inkling2 2-small, fp32 | 200058 | 7912.6 / 10718.5 | 1874.3 / 4690.1 | 3235.3 / 4015.2 |

Over every model at 4k, 16k and 64k tokens the forward takes 0.976x to
1.002x main's time (geomean 0.994x; A/B/A on one GPU), and the backward is
main's. Against the other backends:
- forward: 2.4x to 8.6x native's speed (geomean 5.84x), and 1.04x
  `torch.compile`'s time (geomean; 0.80x to 1.80x). bf16 logits: 0.80x to
  1.04x (worst DeepSeek-V3 16B at 4k tokens); fp32 logits: 1.64x to 1.80x;
- backward: 2.7x to 5.8x native's speed (geomean 4.82x), and 0.90x
  `torch.compile`'s time (geomean; 0.83x to 0.98x).

At the RL generator's counts (`--regime rl`: 16 to 8192 tokens, the
forward under inference mode) the forward takes 0.97x `torch.compile`'s
time (geomean; 0.58x to 1.68x): bf16 logits 0.58x to 1.10x, fp32 logits
0.90x to 1.68x. Main's took 1.18x (0.70x to 2.11x). At the two largest
vocabularies, microseconds (main / triton / `torch.compile`):

| Tokens | Kimi K3.1, V = 163840 | Qwen3.5 397B-A17B, V = 248320 |
|---|---|---|
| 16 | 29.3 / 15.1 / 16.9 | 33.8 / 16.1 / 18.9 |
| 64 | 29.3 / 21.2 / 23.3 | 37.8 / 25.3 / 31.2 |
| 256 | 54.2 / 43.9 / 76.2 | 71.2 / 62.5 / 74.2 |
| 1024 | 108.2 / 103.4 / 104.4 | 157.2 / 148.7 / 172.7 |

Below about 256 tokens bench's times move in steps of about 2 us. The
kernels' own times (CUPTI: the sum of a call's kernels and memsets, L2
flushed before each call, mean of 50 calls, main measured before and after
triton on the same GPU), microseconds:

| Tokens | V | main | triton | `torch.compile` |
|---|---|---|---|---|
| 16 | 163840 | 21.7 | 8.0 | 10.1 |
| 64 | 163840 | 22.1 | 14.1 | 19.3 |
| 256 | 163840 | 47.3 | 39.3 | 70.8 |
| 16 | 248320 | 27.5 | 9.0 | 12.9 |
| 64 | 248320 | 31.0 | 17.8 | 27.2 |
| 256 | 248320 | 65.2 | 57.3 | 69.3 |
| 16 | 128256 | 20.8 | 8.1 | 8.8 |
| 64 | 202048, fp32 | 35.1 | 28.6 | 22.1 |

At up to 64 rows the logits are 3 to 32 MB and the time is latency. Main
runs a program per row (16 to 64 of the 152 SMs busy), reads each row
twice, then nll_loss's kernel adds the loss. The small kernel spreads each
row over 8 programs, keeps the row in registers across the max exchange,
and adds the loss in the same launch. Up to 1024 rows the per-row and
split kernels add the loss too (no nll_loss kernel).

Native's order needs each row's max before its first `exp`, so the forward
reads each row twice, while `torch.compile`'s online softmax reads it once
(with a cheaper, approximate exp; native's `expf` costs about 8 instructions
per element). With bf16 logits the second read comes mostly from L2 and
the forward is bound by its instructions, which it trims (the max in bf16,
the sum's int32 loads), so it runs at about `torch.compile`'s time. fp32
rows are 0.8 MB at V = 200k: with a program per row (two per SM) the rows
in flight are about twice L2, and the forward reads 1.7 times the logits
from DRAM (ncu, 4096 tokens, V = 202048). Spread over 8 programs per row (a
row per SM in flight, the split kernel's layout) it reads 1.08 times the
logits and takes 0.87x to 0.93x the time at 1k to 64k tokens from a cold
L2, but 1.16x to 1.28x right after bf16 GEMMs, as in a training step, so
many fp32 rows keep a program per row. Timed right after bf16 GEMMs, the
forward takes 0.97x to 1.00x main's time at 4k to 64k tokens (V = 248320,
163840 and 128256 bf16, 202048 and 200058 fp32).

The label assert costs at most 0.6 us: against the same launches with
`debug=False`, the forward takes 0.97x to 1.06x the time at 16 and 64
tokens (V = 163840 and 248320 bf16, 202048 fp32 at 16) and 1.00x to 1.01x
at 256 and 16k tokens (V = 248320, 163840, 202048 and 200058).
