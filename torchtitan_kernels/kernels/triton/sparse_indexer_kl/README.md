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
- Forward at K = 512, one kernel: the second kernel's programs compute their
  own rows' max and `log(sum)` (a chunk of a CTA holds whole rows), in the
  first kernel's order, so each slot is read from DRAM once. A CTA takes
  its chunks in pairs: the pair's rows' stats, one row per warp, then the
  two chunks' terms in order. Its ticket counter is zeroed by a memset.
  K = 1024 keeps the two kernels, which are faster there.
- Forward at K = 2048, where a chunk of ATen's sum is one row, in the same
  orders. Slots past a row's last valid slot add nothing to any sum, so
  these kernels skip them, and read the logits, `t` and `w` only where a
  4-vector, a tile or a block has a valid slot:
  - CTAs of up to 4 rows (up to ~2.4k tokens): one kernel. A CTA's program
    (8 warps) computes its 4 rows' stats with 2 warps per row (lane l's
    chain runs through the row's two warps in turn), then adds the rows'
    terms in order; `t` is prefetched into L2 first.
  - More rows per CTA: two kernels. The first takes one warp per row in 4
    tiles of 16 iterations, skips the tiles past the row's last valid slot
    and writes that slot. The second splits each of ATen's CTAs by slots
    into 4 blocks of 512, one program each, that add the CTA's rows in
    order, 4 rows' slots read at once, and skip a row with no valid slot
    in the block. The CTA's last block program to finish runs the CTA's
    halving tree; the last CTA adds the CTAs' sums.
  - Their ticket counters are reset by the kernels (one buffer per device
    and stream), not by a memset.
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
  seeds each; T in {8191, 8192, 16384, 32769, 65536}; and, without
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
| DeepSeek-V4 deepseek_v4_flash | 512 | 159.5 / 115.4 | 29.3 / 25.9 | 33.2 / 26.5 |
| DeepSeek-V4 deepseek_v4_pro | 1024 | 331.9 / 256.8 | 58.1 / 43.8 | 59.9 / 45.9 |
| Kimi K3.1 Kimi-K3.1-Pro | 2048 | 699.2 / 575.4 | 99.2 / 74.3 | 80.8 / 50.5 |

Kimi K3.1 (K = 2048), microseconds, training (forward / backward) and the
RL generator's forward (`--regime rl`):

| tokens | native | torch.compile | triton |
|---|---|---|---|
| 4k | 164.2 / 117.0 | 35.0 / 25.7 | 33.7 / 18.9 |
| 64k | 3342.7 / 2754.9 | 323.3 / 258.2 | 247.4 / 175.8 |
| RL 16 | 49.4 | 32.2 | 18.9 |
| RL 64 | 55.1 | 13.0 | 12.8 |
| RL 256 | 55.5 | 13.0 | 12.8 |
| RL 1k | 73.8 | 30.9 | 16.9 |
| RL 8k | 337.1 | 56.4 | 49.0 |

Below ~256 tokens bench's times move in ~2 us steps, so small differences
there are within one step. Warm (50 back-to-back calls in one CUDA graph),
the RL forward takes 9.1 / 6.6 / 6.5 / 8.6 / 38.0 us per call at 16 / 64 /
256 / 1k / 8k tokens, and `torch.compile`'s 21.3 / 4.6 / 5.2 / 14.6 / 49.0
us.

Over every model at 4k to 64k tokens:
- forward: 3.6x to 13.5x native's speed (geomean 6.17x), and 0.99x
  `torch.compile`'s time (geomean; 0.77x to 1.26x, worst at K = 512 and
  4k tokens; K = 2048 0.77x to 0.96x);
- backward: 3.6x to 15.7x native's speed (geomean 6.52x), and 0.89x
  `torch.compile`'s time (geomean; 0.68x to 1.05x; K = 2048 0.68x to
  0.74x).

The K = 2048 kernels' gains depend on how many slots they can skip.
bench's inputs (the tests') give each row a random prefix of valid slots,
about half the row, and make the last 1/8 of the rows padding. With other
masks (bench's timer, A/B/A on one GPU, against the kernels before the
skipping):
- causal rows, as in Kimi K3.1's 4096-token training sequences (token p
  has min(p + 1, 2048) valid slots): forward 0.97x / 0.93x / 0.90x the
  time at 4k / 16k / 64k tokens, backward 0.79x / 0.80x / 0.80x;
- every slot valid, so nothing to skip: forward 1.12x / 1.03x / 1.00x,
  backward 0.87x / 0.91x / 0.93x. The forward's per-row stats then wait for
  the valid mask before reading the logits, and its CTAs' 4 block
  programs add a ticket and a 512-wide tree per CTA.
