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

- Forward, one kernel: a persistent loop over tokens with a few programs per
  SM. Per token, the partial block's rstd, then every state's score for
  each query (row sums over D), then the softmax over the states and
  `((p_0 * s_0) + p_1 * s_1) + ...`. The scores read the blocks as one tile
  with a row per block, so all the blocks' loads are in flight at once. With
  few tokens in flight, the output's second read of a token's states mostly
  hits L2 instead of DRAM. The kernel saves the per-token rstd and the
  probabilities.
- Backward, three steps:
  - A persistent kernel, one token at a time, computes each state's
    probability gradient (row sums over D, the same tile of blocks), the
    softmax backward, and the rstd's gradient (a row sum).
  - A 2D kernel over (tokens, columns) writes each block's gradient and the
    partial block's.
  - The query's gradient: per state, a sum over T in the order of ATen's
    column sum (the shared `column_sum_order.py`). The M sums are then added
    in the order autograd accumulates them.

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
| 4k | 1422.0 / 2567.1 | 246.6 / 423.9 | 184.3 / 402.2 |
| 16k | 5203.1 / 9054.9 | 840.3 / 1586.6 | 643.2 / 1469.3 |
| 64k | 20228.5 / 35040.3 | 3208.8 / 6323.9 | 2480.9 / 5681.7 |
| 256k | 80729.4 / 139522.4 | 12673.8 / 38061.5 | 9813.5 / 22611.6 |

At 4k to 256k tokens:
- forward: 7.7x to 8.2x native's speed (geomean 8.04x), and 0.75x to 0.77x
  `torch.compile`'s time (geomean 0.77x);
- backward: 6.2x to 6.4x native's speed (geomean 6.22x), and 0.59x to 0.95x
  `torch.compile`'s time (geomean 0.83x).

The other call sites, measured the same way at 4k to 64k tokens with 8
blocks: the full-attention mix (Q = 3, a bf16 partial block) runs at 9.2x
to 10.3x native's speed forward and 8.2x to 8.4x backward, the final mix
(Q = 1, a bf16 partial block) at 8.0x to 8.4x and 6.3x to 6.4x. With one
block the MLP mix runs at 5.5x to 5.6x and 4.6x to 4.8x.

Both passes still read the states twice. About half the bytes of the
forward's second read, for the output, come from L2 (measured with Nsight
Compute at 16k tokens). The backward's second read, for the query's
gradient, goes to DRAM: its sum over tokens follows ATen's column order, so
it can't share the per-token pass.
