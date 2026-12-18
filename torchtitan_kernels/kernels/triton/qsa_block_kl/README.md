# kernels/triton/qsa_block_kl

The `triton` backend of
[`interfaces.qsa_block_kl`](../../../interfaces/qsa_block_kl.py):
hand-written Triton kernels (`kernels.py`) for the summed KL of the QSA
indexer from the teacher over selected blocks, run as custom ops by a
`TritonOp` (`__init__.py`).

Native runs a chain of `[Q, B]` kernels around log_softmax (the -inf mask and
fill, the teacher's mask, row sum, clamp and division, xlogy, the product and
difference) and a sum; its backward runs their gradients and log_softmax's
backward. These kernels do it in one pass per row and direction:

- Forward: one warp per row. It sums `exp(x - max)` in the order of native's
  log_softmax and the masked teacher in the order of native's generic
  reduction, and writes each slot's `xlogy(t, t) - t * log_q` and the row's
  max, `log(sum)` and clamped teacher sum. ATen sums the slots, as native
  does, so the loss sums in native's order at every Q.
- Backward: one warp per row. It sums log_softmax's output gradient `-g * t`
  over the row in the order of native's log_softmax backward, then writes
  `fma(-exp(log_q), S, -g * t)` on used slots, 0 elsewhere.

The orders, which `kernels.py`'s docstring spells out:
- log_softmax's sum and its backward's: lane l of a warp chains slots l,
  l + 32, l + 64, ...; the 32 lanes combine by a butterfly (a halving tree).
- The teacher's row sum: `bw` lanes as native's reduction picks them from Q
  and B, 4 accumulators per lane over the 4-vectors at stride `bw` vectors,
  chained per lane, then a halving tree over the lanes.

The row max needs no particular NaN handling: a NaN score makes the row's
sum, and so every log-prob, NaN, whatever the max.

## Inputs

Contiguous fp32 `scores_QB` and `teacher_QB`, both `[Q, B]`, any Q >= 1, B in
{256, 512, 1024} (every model's B is 512; native's kernels add in other
orders at other B; `kernels.covers`). The teacher takes no gradient, as in
native. The interface runs native on other inputs, such as the smaller B of a
microbatch of fewer than `token_budget` tokens: native is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics; the sum over slots is ATen's reduction |
| Bitwise with native | on the target below | native's softmax and reduction orders, its backward's fma, and the same sum over slots |
| Batch invariant | no | the loss sums over tokens, as native's does |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
Native's order belongs to torch's softmax and reduction kernels and the
compiler they are built with. Other torch builds or GPUs can change it.
Nothing checks the target at run time.

Verified bitwise against native on that target (loss and gradient, byte for
byte):
- B in {256, 512, 1024} at Q in {1, 17, 608, 609, 4096}, 8 seeds each, and
  at Q in {2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 33, 255, 513}, 2 seeds each
  (every teacher-sum lane count);
- rows with +inf or NaN scores, all-NaN and all-+inf rows, and rows of all
  -inf, NaN payloads included.

`tests/test_qsa_block_kl.py` checks each claim at the test cases and every
model at 4096 tokens, and the non-finite rows.

## Performance

`python benchmarks/bench.py qsa_block_kl` on GB300, microseconds:

| Tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4096 | 61.7 / 26.0 | 15.5 / 11.4 | 26.8 / 19.5 |
| 16384 | 148.7 / 64.7 | 26.0 / 22.4 | 51.8 / 44.1 |
| 65536 | 611.5 / 275.3 | 72.3 / 66.0 | 160.8 / 140.5 |
| 262144 | 2469.4 / 1225.4 | 255.1 / 231.9 | 569.6 / 527.5 |

(B = 512, both models.)
- forward: 2.3x to 4.3x native's speed (geomean 3.23x), and 2.04x
  `torch.compile`'s time (geomean; 1.73x to 2.23x);
- backward: 1.3x to 2.3x native's speed (geomean 1.73x), and 2.01x
  `torch.compile`'s time (geomean; 1.71x to 2.27x).

Each row runs on one warp, which keeps native's lane order (lane l holds
slots l, l + 32, ...). The kernels reach 8% to 38% of the DRAM roofline, so
they have room left.
