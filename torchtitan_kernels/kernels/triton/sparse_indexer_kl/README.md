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
- Backward: one warp per row (K <= 1024) or 8 warps (K = 2048). It sums
  log_softmax's output gradient `-g * w` over the row's valid slots in the
  order of native's log_softmax backward, then writes
  `fma(-exp(log_q), S, -g * w)` on valid slots, 0 elsewhere.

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
with no valid slot gets a NaN log-sum, which nothing reads: its terms and
gradients are all masked to 0.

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
| DeepSeek-V4 deepseek_v4_flash | 512 | 162.2 / 114.5 | 38.0 / 26.0 | 34.4 / 26.4 |
| DeepSeek-V4 deepseek_v4_pro | 1024 | 333.0 / 257.3 | 57.2 / 44.2 | 60.1 / 46.2 |
| Kimi K3.1 Kimi-K3.1-Pro | 2048 | 700.7 / 576.3 | 111.8 / 74.3 | 101.9 / 74.9 |

Over every model at 4k to 256k tokens:
- forward: 3.5x to 11.1x native's speed (geomean 6.59x), and 1.02x
  `torch.compile`'s time (geomean; 0.82x to 1.27x, worst at K = 512);
- backward: 3.4x to 10.6x native's speed (geomean 6.65x), and 0.99x
  `torch.compile`'s time (geomean; 0.92x to 1.05x).
