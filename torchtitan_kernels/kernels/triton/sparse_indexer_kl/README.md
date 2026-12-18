# kernels/triton/sparse_indexer_kl

The `triton` backend of
[`interfaces.sparse_indexer_kl`](../../../interfaces/sparse_indexer_kl.py):
hand-written Triton kernels (`kernels.py`) for the summed KL of the indexer
from the teacher over valid slots, run as custom ops by a `TritonOp`
(`__init__.py`).

Native runs a chain of `[T, K]` kernels around log_softmax (masked fills,
the row `any`, xlogy, the product and difference) and a sum; its backward
runs their gradients and log_softmax's backward. These kernels do it in one
pass per row and direction:

- Forward: one warp per row. It masks the logits as native does, sums
  `exp(x - max)` in the order of native's log_softmax, and writes each slot's
  `where(valid, xlogy(w, t) - w * log_q, 0)` and the row's max and
  `log(sum)`. ATen sums the slots, as native does, so the loss sums in
  native's order at every T.
- Backward: one warp per row (K <= 1024) or 8 warps (K = 2048). It sums
  log_softmax's output gradient `-g * w` over the row's valid slots in the
  order of native's log_softmax backward, then writes
  `fma(-exp(log_q), S, -g * w)` on valid slots, 0 elsewhere.

The orders, which `kernels.py`'s docstring spells out:
- Forward, and the backward's sum for K <= 1024: lane l of a warp chains
  slots l, l + 32, l + 64, ...; the 32 lanes combine by a butterfly (a
  halving tree).
- The backward's sum for K = 2048: 256 lanes, each chaining the elements of
  its 4-vectors t and t + 256; halving trees within each warp and over the
  8 warps.

The row max needs no particular NaN handling: a NaN logit in a valid slot
makes the row's sum, and so every log-prob, NaN, whatever the max.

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
| Deterministic | yes | fixed launch shapes, no atomics; the sum over slots is ATen's reduction |
| Bitwise with native | on the target below | native log_softmax's orders, its backward's fma, and the same sum over slots |
| Batch invariant | no | the loss sums over tokens, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's softmax kernels and the compiler they are
built with. Other torch builds or GPUs can change it. Nothing checks the
target at run time.

Verified bitwise against native on that target (loss and gradient, byte for
byte):
- K in {512, 1024, 2048}, with and without `mass_weighted`, at T in {1, 17,
  608, 609, 4096}, 8 seeds each;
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
| DeepSeek-V4 deepseek_v4_flash | 512 | 161.5 / 114.2 | 37.7 / 26.5 | 41.6 / 26.8 |
| DeepSeek-V4 deepseek_v4_pro | 1024 | 332.1 / 258.3 | 57.3 / 43.7 | 75.8 / 45.7 |
| Kimi K3.1 Kimi-K3.1-Pro | 2048 | 700.0 / 575.7 | 111.3 / 73.4 | 159.1 / 74.9 |

Over every model at 4k to 256k tokens:
- forward: 2.7x to 8.2x native's speed (geomean 4.75x), and 1.43x
  `torch.compile`'s time (geomean; 1.10x to 1.79x, worst at K = 2048);
- backward: 3.7x to 10.6x native's speed (geomean 6.70x), and 1.00x
  `torch.compile`'s time (geomean; 0.93x to 1.04x).
