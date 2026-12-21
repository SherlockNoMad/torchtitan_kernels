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
    partial block's: for each block, and for an fp32 partial block, as two
    tensors (below).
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
- With Q = 3 or 4, a state's two gradient contributions (the output's
  multiply's, then the score's) are each summed over the queries from +0
  (ATen's reduction over a strided dim, whose 4 accumulators then hold one
  query each). The normed partial block's are then added.
- The RMSNorm's backward follows autograd's formulas op by op: the rsqrt's
  `(-0.5 * grad) * rstd^3`, the mean's multiply by fp32(1 / D), and the two
  contributions to `p`, the multiply's `grad * rstd` and then the square's
  `grad * (2 p)`. For a bf16 partial block they are added in fp32, then cast,
  as native's cast adds them.
- The query's gradient adds the states' column sums last state first: the
  order autograd runs their nodes in.
- `rsqrt` is ATen's `rsqrtf` (`rsqrt.approx.f32`, denormals kept).

The launch shapes (tokens per program, warps, columns per program) never
change the bits.

Native reads each block twice (its score's multiply, then the output's) and
an fp32 partial block twice (the square, then the multiply), so autograd gets
their gradients as two terms each, the later read's first, and adds each to
what the input's other uses passed before. In Inkling 2 some of them come
first: the later mixes read the same blocks, and a layer's residual reads its
MLP mix's fp32 partial block. Native computes `fl(fl(B0 + A) + B)`, one summed
gradient would give `fl(B0 + fl(A + B))`. So the backward writes the two terms
as two tensors, and the op takes each block, and an fp32 partial block, a
second time as a view (`__init__.py`): autograd adds the first term to the
input's gradient and the second, through the view's node, right after it, as
it adds native's.

## Inputs

An fp32 query `[D]` or `[Q, D]` with Q in {1, 3, 4} (Inkling 2 Mini's
message mixes take Q = 4, the query a slice of the `[core layers, 4, D]`
message queries), an fp32 or bf16 partial block `[T, D]` and 1 to 8 fp32
block snapshots `[T, D]`, all contiguous, any T >= 1, and D a multiple of 4
(up to the width at which ATen splits a row across warps). `eps` is a
runtime argument. `kernels.covers` checks these; the interface runs native
on other inputs, which is bitwise with itself.

## Numerics

| Property | Holds | Why |
|---|---|---|
| Deterministic | yes | fixed launch shapes, no atomics |
| Bitwise with native | on the target below | every rounding and order of native's ATen kernels, and each block's and an fp32 partial block's gradient handed to autograd as native's two terms |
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
  over T in 4 pieces);
- through Inkling 2 Mini's layers 18 to 23 (the attention and MLP mixes of
  a layer read the same blocks, later mixes read them again, the residual
  reads the MLP mix's fp32 partial block), on inputs and output gradients
  captured from training steps 1 and 2 (T = 8192, D = 2304): every block's
  and every MLP partial block's gradient equals the one autograd accumulated
  in the training run;
- Inkling 2 Mini's message mix (Q = 4, the query a `[4, D]` slice of the
  message queries) at D = 2304 and 4608, with a bf16 and an fp32 partial
  block: 1, 2 and 8 blocks at T in {1, 2, 3, 15, 16, 17, 129, 1000}, 2 seeds,
  and with extreme values at T in {1, 2, 3, 4, 5, 16, 129, 1000}; 1, 3, 4 and
  8 blocks at T in {4, 4096, 8192}, and 1 block at T = 8192 with extreme
  values, 3 seeds; past the query gradient's 32-bit split
  (from T = 58255 at D = 2304): T = 65536 and 131072 at 1 and 2 blocks, and
  T = 65536 with extreme values; T = 65536 at D = 4608;
- in Inkling 2 Mini's training (benchmarks/e2e, deterministic, 4 steps),
  with only this kernel and with every kernel: loss, grad norm and every
  parameter's gradient equal native's, and no call runs native.

`tests/test_inkling2_block_mix.py` checks each claim at the test cases and
the model at 4096 tokens, and the gradients where other uses of every input
add to them.

## Performance

`python benchmarks/bench.py inkling2_block_mix` on GB300 (the MLP mix: Q = 1,
an fp32 partial block and 8 blocks), microseconds:

| tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4k | 1422.7 / 2568.6 | 242.2 / 430.3 | 180.4 / 806.2 |
| 16k | 5198.8 / 9051.8 | 839.2 / 1586.2 | 652.5 / 3015.1 |
| 64k | 20214.7 / 35034.1 | 3211.2 / 6333.8 | 2491.1 / 11873.1 |
| 256k | 80709.2 / 139450.9 | 12671.0 / 37982.1 | 9862.7 / 47363.8 |

At 4k to 256k tokens:
- forward: 7.9x to 8.2x native's speed (geomean 8.04x), and 0.75x to 0.78x
  `torch.compile`'s time (geomean 0.77x);
- backward: 2.9x to 3.2x native's speed (geomean 3.02x), and 1.25x to 1.90x
  `torch.compile`'s time (geomean 1.70x).

The backward writes each block's gradient, and an fp32 partial block's, as
two terms, and autograd adds them: an fp32 `[T, D]` add per block and per
fp32 partial block, outside the kernels. The kernels alone take 551 us at 4k
tokens and 7472 us at 64k (the adds about 4.4 ms more). Native, in the
model, materializes and adds the same two terms; `torch.compile` (one fused
gradient per input) rounds as native only for inputs with no other use. With
another use of every input whose gradient arrives first, as in Inkling 2,
the whole backward at 8k tokens takes 2801 us against native's 6169 (the MLP
mix) and 3585 against 16035 (the full-attention mix, Q = 3, a bf16 partial
block).

Inkling 2 Mini's message mix (Q = 4, a bf16 partial block, 1 block,
D = 2304), the same run:

| tokens | native fwd / bwd | torch.compile fwd / bwd | triton fwd / bwd |
|---|---|---|---|
| 4k | 556.2 / 1192.2 | 66.1 / 148.0 | 64.0 / 246.6 |
| 16k | 2115.9 / 4417.2 | 216.1 / 492.2 | 228.5 / 869.7 |
| 64k | 8274.3 / 17327.7 | 788.0 / 1850.7 | 884.2 / 3362.8 |
| 256k | 32960.6 / 69922.6 | 3226.7 / 7099.5 | 3502.3 / 13422.1 |

Forward 8.7x to 9.4x native's speed (geomean 9.18x) and 0.97x to 1.12x
`torch.compile`'s time (geomean 1.06x); backward 4.8x to 5.2x native's speed
(geomean 5.07x) and 1.67x to 1.89x `torch.compile`'s time (geomean 1.78x),
for the two-term gradients above.

The other call sites, measured the same way at 4k to 64k tokens with 8
blocks: the full-attention mix (Q = 3, a bf16 partial block) runs at 9.5x
to 10.5x native's speed forward and 6.0x to 6.1x backward, the final mix
(Q = 1, a bf16 partial block) at 8.1x to 8.8x and 3.2x to 3.4x. With one
block the MLP mix runs at 5.3x to 5.6x and 2.9x to 3.0x.

Both passes still read the states twice. About half the bytes of the
forward's second read, for the output, come from L2 (measured with Nsight
Compute at 16k tokens). The backward's second read, for the query's
gradient, goes to DRAM: its sum over tokens follows ATen's column order, so
it can't share the per-token pass.
