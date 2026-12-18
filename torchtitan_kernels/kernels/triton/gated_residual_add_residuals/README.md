# kernels/triton/gated_residual_add_residuals

The `triton` backend of
[`interfaces.gated_residual_add_residuals`](../../../interfaces/gated_residual_add_residuals.py):
hand-written Triton kernels (`kernels.py`) for Qwen3.8 Flash Next's (and
Qwen4's) gated residual write, `residual_TSD + write_TS * update_TD` with
the S = 4 streams side by side in `[T, C]`, run as custom ops by a
`TritonOp` (`__init__.py`).

Native computes it with a bf16 mul and a bf16 add. Its backward passes the
output gradient on as the residual's gradient. For the mul it forms the
bf16 products `grad * write` and `grad * update` on `[T, S, D]`, and sums
them with ATen's reductions (fp32 accumulation, cast to bf16): over S for
the update, over D for the write gates. These kernels:

- Forward: one pass, `bf16(residual + bf16(update * write))` per stream.
- Backward: one pass. It reads the gradient once and writes both sums,
  without storing the products. The residual's gradient is the output
  gradient itself (`grads` entry `("tangent", 0)`), as native's is.

Both sums follow ATen's order:

- Over S, a strided dim of 4: 4 accumulators from +0, one product each,
  added in order. So four -0 products give +0, as native's do.
- Over D, a contiguous row of the T * S rows: W lanes per row, from
  setReduceConfig. W is 32 from 16 rows on, and 64 or 128 for 1 to 3 tokens.
  Lane w loads the 8-element vectors w, w + W, ...; element i of each vector
  adds into the lane's accumulator i, from +0. The 8 accumulators add in
  order, then the lanes combine by a halving tree.

## Inputs

Contiguous bf16 `update_TD` `[T, D]`, `residual_TC` `[T, 4 * D]` and
`write_TS` `[T, 4]`, with T >= 1 and D a multiple of 8 from 256 to 4096
(there ATen loads 8-element vectors and gives a row 32 to 128 lanes of one
block). `kernels.covers` checks these. The interface runs native on other
inputs (no model's), which is what the kernels match.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | native's rounding op by op, and ATen's order for both sums |
| Batch invariant | yes | as native: each token's sums are its own |

Target: GB300 (sm_103) with torch 2.17.0.dev20261215+cu132 and Triton 3.9.0.
The sums' order belongs to ATen's reductions; other torch builds can change
it. Nothing checks the target at run time.

Verified bitwise against native on that target, forward and all three
gradients:
- the models' D = 2048 and 2560 at T in {1, 2, 3, 4, 5, 17, 129, 256, 4096,
  16384, 65536}, 4 seeds each, with normal, wide-range (2^-30 to 2^30), +0
  and -0 inputs, and an all -0 output gradient;
- D in {256, 264, 1024, 4096} at T in {1, 2, 17, 4096}, 2 seeds each;
- T = 2^18 at D = 2048 and 2560, and 2^18 + 129 at D = 2560: `[T, C]` at
  2^31 elements and past it, where ATen splits the tensors for 32-bit
  indexing.

`tests/test_gated_residual_add_residuals.py` checks each claim at the test
cases and every use at 4096 tokens.

## Performance

`python benchmarks/bench.py gated_residual_add_residuals` on GB300,
microseconds at 16k tokens (median of 2 runs):

| Model | D | native fwd / bwd | torch.compile fwd / bwd | inductor_triton fwd / bwd | triton fwd / bwd |
|---|---|---|---|---|---|
| Qwen3.8 Flash Next 125B-A6B-text | 2560 | 491.6 / 955.7 | 110.3 / 137.1 | 118.8 / 137.9 | 112.2 / 107.7 |
| Qwen4 35B-A3B | 2048 | 393.9 / 771.7 | 89.5 / 111.9 | 96.9 / 112.5 | 90.9 / 91.7 |

At 4k to 256k tokens:
- forward and backward together: 4.98x to 7.36x native's speed (geomean
  6.41x; inductor_triton's 5.68x), and 0.89x to 0.99x `torch.compile`'s
  time;
- forward: 3.6x to 4.5x native's speed, and 1.01x to 1.06x
  `torch.compile`'s time;
- backward: 6.2x to 10.7x native's speed, and 0.73x to 0.94x
  `torch.compile`'s time.
