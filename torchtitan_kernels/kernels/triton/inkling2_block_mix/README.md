# kernels/triton/inkling2_block_mix

The `triton` backend of
[`interfaces.inkling2_block_mix`](../../../interfaces/inkling2_block_mix.py):
hand-written Triton kernels (`kernels.py`) for Inkling 2's block mix,
`sum_B softmax_B(s_TBD . q_QD / sqrt(D)) * s_TBD`, run as custom ops by a
`TritonOp` per block count (`__init__.py`).

Native runs one ATen kernel per op in fp32: the partial block's RMSNorm, then
per state (the B block snapshots, then the normed partial block) a
`[T, Q, D]` product and a sum over D for the scores, the scale, the warp
softmax over the M = B + 1 states, and a multiply and an add per state for
the output. Its autograd runs about 12 kernels per state, four of them
writing an fp32 `[T, Q, D]`. These kernels read the states in place, write
no `[T, Q, D]` but the output, and keep every rounding and every order of
native's:

- Forward, two kernels: per token, the partial block's rstd and each state's
  score for each query (row sums over D); then per token and column block,
  the softmax over the states and `((p_0 * s_0) + p_1 * s_1) + ...`. They
  save the per-token rstd and the probabilities.
- Backward: one kernel per token computes each state's probability gradient
  (a row sum), the softmax backward, each block's gradient, the rstd's
  gradient (a row sum) and the partial block's gradient. Then the query's
  gradient: per state, a sum over T in the order of ATen's column sum (the
  shared `column_sum_order.py`), and the M sums added as autograd
  accumulates them.

The orders, from ATen's kernels (`kernels.py`'s docstring spells out each
rounding):
- A row sum over D is ATen's reduction of a contiguous fp32 `[R, D]`
  (R = T for the RMSNorm, T * Q for the scores). Each row has W lanes: 32
  from 16 rows on (the shared `row_sum_order.py`), more below. Lane x adds
  its 16-byte vectors x, x + W, ... into 4 accumulators, then chains them,
  then the lanes combine by a halving tree. The mean multiplies by ATen's
  fp32 factor.
- The softmax is ATen's warp softmax: next_pow2(M) lanes with the padding
  masked, CUDA's `expf`, a halving-tree sum and IEEE division. Its backward
  is `tmp - probs * sum(tmp)` with nvcc's contraction, the sum from +0.
- With Q = 3, a state's two gradient contributions are each summed over the
  queries from +0 (ATen's reduction over a strided dim), then added.
- The RMSNorm's backward follows autograd's formulas op by op: the rsqrt's
  `(-0.5 * grad) * rstd^3`, the mean's multiply by fp32(1 / D), the square's
  `grad * (2 p)`, and the two contributions to `p` added.
- The query's gradient adds the states' column sums last state first: the
  order autograd runs their nodes in.
- `rsqrt` is ATen's `rsqrtf` (`rsqrt.approx.f32`, denormals kept).

The launch shapes (tokens per program, warps, columns per program) never
change the bits.

## Inputs

An fp32 query `[D]` or `[Q, D]` with Q in {1, 3}, an fp32 or bf16 partial
block `[T, D]` and 1 to 8 fp32 block snapshots `[T, D]`, all contiguous, any
T >= 1, and D a multiple of 4 (up to the width at which ATen splits a row
across warps). `eps` is a runtime argument. `kernels.covers` checks these;
the interface runs native on other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | every rounding and order of native's ATen kernels |
| Batch invariant | no, as native | below 16 rows (tokens, or tokens x queries) ATen's row sums take more lanes per row; from 16 rows on each token is computed alone |

Target: GB300 (sm_103, 152 SMs) with torch 2.17.0.dev20261215+cu132 and
Triton 3.9.0. The orders are ATen's, and its column sum's blocking depends on
the GPU's SM count. Other torch builds or GPUs can change them. Nothing
checks the target at run time.

Verified bitwise against native on that target, for the output and every
gradient (query, partial block, each block), at D = 4608:
- the three call sites (Q = 1 with an fp32 partial, Q = 3 with a bf16
  partial, Q = 1 with a bf16 partial), 1 to 8 blocks each, at T in
  {1, 2, 3, 15, 16, 17, 129, 1000, 4096}, 3 random seeds;
- the same with extreme values, 2 seeds: partial rows scaled by 10^(4 z)
  (z standard normal), zero and -0 partial rows, -0 block rows, queries x30
  (saturated softmaxes, subnormal and zero probabilities), and tangent rows
  scaled by 10^(3 z) or -0;
- T = 65536 at every call site and block count, and with extreme values at
  1 and 8 blocks;
- past ATen's 32-bit index split of the query gradient's sum over T (and of
  the row sums), from T = 38837 for Q = 3 and T = 116509 for Q = 1:
  T = 65536 above, T = 131072 at every call site (2 and 8 blocks for the
  MLP mix, 1 block for the full-attention mix, 2 blocks with extreme values
  for the final mix), and T = 262144 for the MLP mix at 2 blocks (the sum
  over T in 4 pieces).

`tests/test_inkling2_block_mix.py` checks each claim at the test cases and
the model at 4096 tokens.

## Performance

`python benchmarks/bench.py inkling2_block_mix` on GB300 (the MLP mix: Q = 1,
an fp32 partial block and 8 blocks), microseconds:

| tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4k | 1422.8 / 2571.0 | 246.9 / 424.8 | 233.7 / 521.6 |
| 16k | 5194.1 / 9059.3 | 842.6 / 1586.6 | 877.7 / 1733.6 |
| 64k | 20208.5 / 34978.5 | 3210.3 / 6322.5 | 3395.4 / 6590.4 |
| 256k | 80615.8 / 139266.7 | 12682.3 / 38057.3 | 13644.3 / 25440.0 |

At 4k to 256k tokens:
- forward: 5.9x to 6.1x native's speed (geomean 5.97x), and 1.03x
  `torch.compile`'s time (geomean, 0.94x to 1.08x);
- backward: 4.9x to 5.5x native's speed (geomean 5.23x), and 0.98x
  `torch.compile`'s time (geomean, 0.67x to 1.23x).

The other call sites, measured the same way at 4k to 64k tokens with 8
blocks: the full-attention mix (Q = 3, a bf16 partial block) runs at 9.4x
to 10.0x native's speed forward and 6.1x to 7.8x backward, the final mix
(Q = 1, a bf16 partial block) at 6.3x to 6.4x and 5.0x to 5.5x. With one
block the MLP mix runs at 5.1x to 5.2x and 3.8x to 4.3x.

The kernels read the states twice: forward for the scores, then the output;
backward for the probabilities' gradients, then the query's, whose sum over
tokens follows ATen's column order and so can't share the per-token pass.
