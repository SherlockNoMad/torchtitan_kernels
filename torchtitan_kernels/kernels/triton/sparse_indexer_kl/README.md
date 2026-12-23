# kernels/triton/sparse_indexer_kl

The `triton` backend of
[`interfaces.sparse_indexer_kl`](../../../interfaces/sparse_indexer_kl.py):
hand-written Triton kernels (`kernels.py`) for the summed KL of the indexer
from the teacher over valid slots, run as custom ops by a `TritonOp`
(`__init__.py`).

Native runs a chain of `[T, K]` kernels around log_softmax (masked fills,
the row `any`, xlogy, the product and difference) and a sum; its backward
runs their gradients and log_softmax's backward. These kernels:

- Forward, two kernels. The first takes one warp per row and writes the
  row's max and `log(sum)`, summing `exp(x - max)` in the order of native's
  log_softmax. The second adds every slot's
  `where(valid, xlogy(w, t) - w * log_q, 0)` in the order of ATen's sum,
  one program per CTA of the launch ATen picks for `T * K` values; the last
  CTA to finish adds the CTAs' sums as ATen's sum does. The terms never go
  to memory, and the loss sums in native's order at every T. Past 2^29
  slots native's sum splits for 32-bit indexing; the kernels then write the
  terms and run native's sum on them.
- Forward at RL token counts (every K up to 128 tokens but 1 at K = 2048,
  K = 512 and 1024 up to 1024), one kernel with one program per row (4
  warps), which computes the row's stats (lane l's chain runs through the 4
  warps in turn) and terms and stores the terms to a scratch. ATen's chunk
  (2048 slots past 2048 values) holds whole rows. The last of a CTA's row
  programs to finish (an atomic ticket per CTA) adds the CTA's chunks'
  terms in order and runs the CTA's halving tree; the last CTA adds the
  CTAs' sums. When ATen's sum has one CTA of more than 4 chunks (K = 512
  below 256 tokens, K = 1024 below 128, K = 2048 below 64) and at least 32
  rows, 16 finisher programs (the grid's last) wait for the row programs,
  each adds every chunk at its 32 of the CTA's 512 threads, and the last to
  finish runs the CTA's tree. It reads every slot (no skipping), but
  spreads the rows over as many SMs, where one program per CTA leaves most
  SMs idle (16 CTAs at 64 Kimi K3.1 tokens, one CTA of every row below 256
  DeepSeek-V4 flash tokens), and the finishers spread a single CTA's sum,
  which one program reads at about 50 GB/s.
- Forward at K = 512, other token counts, one kernel: the second kernel's programs compute their
  own rows' max and `log(sum)` (a chunk of a CTA holds whole rows), in the
  first kernel's order, so each slot is read from DRAM once. A CTA takes
  its chunks in pairs: the pair's rows' stats, one row per warp, then the
  two chunks' terms in order. Its last CTA resets its ticket counter.
  K = 1024 keeps the two kernels, which are faster there.
- Forward at K = 2048, where a chunk of ATen's sum is one row, in the same
  orders. Slots past a row's last valid slot add nothing to any sum, so
  these kernels (all but the first below) skip them, and read the logits,
  `t` and `w` only where a 4-vector, a tile or a block has a valid slot:
  - 2 to 128 tokens: the one-program-per-row kernel above.
  - Other CTAs of up to 4 rows (1 token, and 129 to ~2.4k): one kernel. A CTA's program
    (8 warps) computes its 4 rows' stats with 2 warps per row (lane l's
    chain runs through the row's two warps in turn), then adds the rows'
    terms in order; `t` is prefetched into L2 first.
  - More rows per CTA: two kernels. The first takes one warp per row in 4
    tiles of 16 iterations, skips the tiles past the row's last valid slot
    and writes that slot. The second adds each CTA's rows in order:
    - up to 8 rows per CTA (up to ~4.8k tokens), one program per CTA, which
      reads each row up to its last valid slot (as main's CTA sum, plus
      the skip);
    - more rows, 4 programs per CTA, one per block of 512 slots, that read
      4 rows' slots at once and skip a row with no valid slot in the
      block. The CTA's last block program to finish runs the CTA's halving
      tree; the last CTA adds the CTAs' sums.
  - Their ticket counters are reset by the kernels, not by a memset.
- Every forward ticket counter but the two-kernel path's (its first
  kernel zeroes that one) comes from a `TicketPool`
  ([`ticket_pool.py`](../ticket_pool.py)): no call and no graph replay
  needs a memset.
- Backward: one warp per row (K <= 1024) or 8 warps (K = 2048). It sums
  log_softmax's output gradient `-g * w` over the row's valid slots in the
  order of native's log_softmax backward, then writes
  `fma(-exp(log_q), S, -g * w)` on valid slots, 0 elsewhere. At K = 2048
  it reads each slot once, and `w` and the logits only in 4-vectors with a
  valid slot.

The orders, which `kernels.py`'s docstring spells out:
- The row sums of the forward, and the backward's sum for K <= 1024: lane l
  of a warp chains slots l, l + 32, l + 64, ...; the 32 lanes combine by a
  butterfly (a halving tree).
- The loss (Reduce.cuh on `T * K` contiguous fp32 values): CTAs of BW = 512
  threads (fewer below 2048 values), as many CTAs as ATen picks from the
  size and the GPU's SM count. Thread t of CTA c keeps 4 accumulators that
  add slots `4 BW g + 4 t + e` of chunks g = c, c + CTAs, ... in order, then
  `((a0 + a1) + a2) + a3`, then a halving tree over the CTA's threads; over
  the CTAs, thread t adds the sums of CTAs t, t + BW, ... in order, then a
  halving tree.
- The backward's sum for K = 2048: 256 lanes, each chaining the elements of
  its 4-vectors t and t + 256; halving trees within each warp and over the
  8 warps.

The row max needs no particular NaN handling: a NaN logit in a valid slot
makes the row's sum, and so every log-prob, NaN, whatever the max. A row
with no valid slot gets a NaN (or, at K = 2048, -inf) log-sum, which
nothing reads: its terms and gradients are all masked to 0.

## Inputs

Contiguous fp32 `p_TK`, `t_TK`, `logits_TK` and bool `slot_valid_TK`, all
`[T, K]`, any T >= 1, K in {512, 1024, 2048} (every model's `index_topk`;
native's softmax kernels add in other orders at other K). `p_TK` and `t_TK`
take no gradient (`kernels.covers`). The interface runs native on other
inputs, such as the smaller K of a microbatch whose longest document is
shorter than `index_topk * compress_ratio`: native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes; the loss adds in ATen's sum's order (an atomic ticket only picks which CTA adds the CTAs' sums) |
| Bitwise with native | on the target below | native log_softmax's orders, its backward's fma, and ATen's sum's order |
| Batch invariant | no | the loss sums over tokens, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's softmax and reduction kernels and the
compiler they are built with. Other torch builds or GPUs can change it. The
loss's launch follows the GPU's SM count, as ATen's does. Nothing checks
the target at run time.

Verified bitwise against native on that target (loss and gradient, byte for
byte):
- K in {512, 1024, 2048}, with and without `mass_weighted`: 40 T from 1 to
  4097 (around 1, 16, 32, 64, 128, 256, 512, 608, 1024, 2048 and 4096), 3
  seeds each; again with the one-program-per-row forward and its
  finishers, 28 T from 1 to 1025 at K = 512 and 1024 and 16 T from 1 to 129
  at K = 2048, both weightings, 3 seeds each; T in {8191, 8192, 16384, 32769, 65536}; and, without
  `mass_weighted`, T = 2^29 / K (the largest loss summed in-kernel) and
  2^29 / K + 1 (native's sum splits);
- rows with +inf, -inf or NaN logits and rows of all -inf or all NaN, in
  valid slots (NaN loss) and in invalid ones (masked), NaN payloads
  included.

`tests/test_sparse_indexer_kl.py` checks each claim at the test cases and
every model at 4096 tokens, and the non-finite rows.

## Performance

`python benchmarks/bench.py sparse_indexer_kl` on GB300, microseconds at 16k
tokens:

| Model | K | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|
| DeepSeek-V4 deepseek_v4_flash | 512 | 158.6 / 115.5 | 28.2 / 26.2 | 31.7 / 25.4 |
| DeepSeek-V4 deepseek_v4_pro | 1024 | 331.5 / 256.7 | 57.0 / 43.7 | 59.9 / 45.6 |
| Kimi K3.1 Kimi-K3.1-Pro | 2048 | 700.2 / 576.4 | 99.4 / 74.5 | 80.3 / 49.6 |

Kimi K3.1 (K = 2048), microseconds, training (forward / backward) and the
RL generator's forward (`--regime rl`):

| tokens | native | torch.compile | triton |
|---|---|---|---|
| 4k | 164.1 / 116.7 | 34.7 / 25.8 | 35.3 / 18.9 |
| 64k | 3340.7 / 2754.2 | 323.0 / 258.2 | 247.3 / 174.8 |
| RL 16 | 49.4 | 32.2 | 18.9 |
| RL 64 | 55.1 | 13.0 | 12.8 |
| RL 256 | 55.5 | 13.0 | 12.8 |
| RL 1k | 73.8 | 30.9 | 16.9 |
| RL 8k | 337.1 | 56.4 | 49.0 |

Below ~256 tokens bench's times move in ~2 us steps, so small differences
there are within one step. Warm (50 back-to-back calls in one CUDA graph),
the RL forward takes 9.1 / 6.6 / 6.5 / 8.6 / 38.0 us per call at 16 / 64 /
256 / 1k / 8k tokens, and `torch.compile`'s 21.3 / 4.6 / 5.2 / 14.6 / 49.0
us. (Those times predate the one-program-per-row forward.)

The RL forward's kernel time (bench's `fwd_kernel_us`, CUPTI, which leaves
out the launch and the steps), microseconds, native / `torch.compile`
(the faster of 2 compiles) / triton:

| tokens | deepseek_v4_flash (K = 512) | deepseek_v4_pro (K = 1024) | Kimi K3.1 (K = 2048) |
|---|---|---|---|
| 16 | 27.3 / 8.2 / 4.7 | 30.5 / 14.4 / 5.5 | 38.6 / 24.9 / 6.6 |
| 32 | 30.3 / 13.6 / 5.3 | 32.9 / 24.3 / 6.0 | 42.3 / 5.7 / 7.3 |
| 64 | 31.9 / 23.7 / 5.9 | 38.1 / 7.1 / 6.6 | 40.3 / 5.8 / 7.6 |
| 128 | 34.8 / 5.4 / 6.5 | 35.5 / 7.2 / 6.6 | 40.7 / 6.1 / 7.6 |
| 256 | 34.2 / 5.3 / 6.9 | 37.2 / 7.2 / 7.0 | 43.7 / 6.6 / 8.7 |
| 1k | 37.4 / 6.1 / 8.4 | 45.8 / 8.8 / 9.9 | 62.8 / 24.2 / 12.6 |

The one-program-per-row forward takes 0.16x to 0.85x the kernel time of
the kernels it replaces on DeepSeek-V4 (one program per CTA, which at one
CTA, below 256 flash or 128 pro tokens, did every row itself: 40 us at 128
flash tokens), and on Kimi K3.1 0.52x / 0.49x / 0.87x / 0.91x at 16 / 32 /
64 / 128 tokens (finishers: 0.90x at 32). Its two tickets (the CTA's, then
the CTAs') cost about 3 us at 64 Kimi K3.1 tokens, about what spreading the
rows saves past ~192 Kimi K3.1 or ~2k DeepSeek-V4 tokens, so larger counts
keep the other kernels. `torch.compile` (not bitwise) sums each row first,
then the rows, which takes no exchange between programs; it stays ahead
at 128 flash tokens and up, at 1k pro tokens and at 32 to 256 Kimi K3.1
tokens. Its own time varies with the configs
it autotunes to (24.9 and 5.7 us at 16 and 32 Kimi K3.1 tokens).

Over every model at 4k to 64k tokens:
- forward: 4.0x to 13.5x native's speed (geomean 6.26x), and 0.98x
  `torch.compile`'s time (geomean; 0.77x to 1.13x, worst at K = 512 and
  4k tokens; K = 2048 0.77x to 1.02x);
- backward: 3.6x to 15.8x native's speed (geomean 6.58x), and 0.88x
  `torch.compile`'s time (geomean; 0.67x to 1.04x; K = 2048 0.67x to
  0.73x).

The K = 2048 kernels' gains depend on how many slots they can skip.
bench's inputs (the tests') give each row a random prefix of valid slots,
about half the row, and make the last 1/8 of the rows padding. Time
against the kernels without the skipping, with other masks too (bench's
timer, A/B/A on one GPU), at 4k / 6k / 8k / 16k / 64k tokens:

| valid slots | forward | backward |
|---|---|---|
| bench's | 0.90 / 0.81 / 0.78 / 0.76 / 0.73 | 0.70 / 0.64 / 0.66 / 0.66 / 0.65 |
| causal (1) | 0.92 / 0.90 / 0.93 / 0.94 / 0.91 | 0.79 / 0.75 / 0.80 / 0.79 / 0.80 |
| all | 1.00 / 1.08 / 1.07 / 1.04 / 1.01 | 0.87 / 0.86 / 0.88 / 0.91 / 0.93 |

(1) As in Kimi K3.1's 4096-token training sequences: token p has
min(p + 1, 2048) valid slots.

With every slot valid there is nothing to skip, and from ~5k to ~16k
tokens the forward takes longer than the kernels without the skipping
(at 4k, 1.00x to 1.04x across runs and GPUs): its per-row stats wait for
the valid mask before reading the logits, with fewer rows in flight (91
registers against 80), and its 4 block programs per CTA take 2 waves
where one program per CTA takes one.
